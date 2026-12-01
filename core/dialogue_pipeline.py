"""
Topic -> two-character explainer reel.

    1. DialogueWriter     LLM writes a speaker/emotion-tagged conversation + visual cues
    2. VoiceGenerator     each line voiced with its character's clone, stitched, word-timed
    3. Visuals            image cards (web search) and code cards (Pygments)
    4. Renderer           single FFmpeg pass: gameplay + cards + avatars + karaoke + audio
"""

import logging
import os
import re
from typing import List, Optional

from config.settings import settings
from core.dialogue_writer import DialogueWriter
from core.script_model import DialogueScript, parse_line_numbers
from core.reel_report import StageTimer, write_report
from core.script_review import ScriptRequirements

log = logging.getLogger(__name__)


def slugify(text: str, max_len: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len] or "reel"


class DialogueReelPipeline:
    """Heavy models (LLM client, TTS) are created lazily so a saved script can
    be rendered without an LLM, and a dry run never loads the TTS model."""

    def __init__(self, reuse_voices: bool = True, drawn_visuals_only: bool = False):
        self.drawn_visuals_only = drawn_visuals_only   # no web image search at all
        self.reuse_voices = reuse_voices   # reuse cached line audio when text/voice/emotion are unchanged
        self._writer: Optional[DialogueWriter] = None
        self._voice = None
        self._images = None
        os.makedirs(settings.TEMP_DIR, exist_ok=True)
        os.makedirs(settings.OUTPUT_DIR, exist_ok=True)

    @property
    def writer(self) -> DialogueWriter:
        if self._writer is None:
            from providers.llm.factory import get_llm_provider
            self._writer = DialogueWriter(get_llm_provider())
        return self._writer

    @property
    def voice(self):
        if self._voice is None:
            from services.qwen_tts_generator import VoiceGenerator
            self._voice = VoiceGenerator(use_cache=self.reuse_voices)
        return self._voice

    @property
    def images(self):
        if self._images is None:
            from services.image_fetcher import ImageFetcher
            from services.image_judge import ImageJudge
            judge = None
            try:
                from providers.llm.factory import get_llm_provider
                judge = ImageJudge(get_llm_provider(temperature=0.0).get_model())
            except Exception as e:  # no LLM configured: keyword ranking only
                log.warning(f"Image judge disabled ({e})")
            from services.image_vision import ImageVerifier
            self._images = ImageFetcher(cache_dir=settings.IMAGE_CACHE_DIR, judge=judge, vision=ImageVerifier())
        return self._images

    # ------------------------------------------------------------------

    def requirements_for(self, lines: int) -> ScriptRequirements:
        """Script targets for a reel of about `lines` lines (~one visual per two lines)."""
        return ScriptRequirements(
            allow_images=not self.drawn_visuals_only,
            min_lines=max(6, lines - 2), max_lines=lines + 3,
            min_words=max(60, lines * 10), max_words=lines * 16,
            min_visuals=max(4, lines // 2), max_visuals=lines // 2 + 4,
        )

    def write_script(self, topic: str, cast: List[str], lines: int = 14) -> DialogueScript:
        script = self.writer.generate(topic, cast, self.requirements_for(lines))
        path = os.path.join(settings.OUTPUT_DIR, f"{slugify(topic)}_script.json")
        script.to_json(path)
        log.info(f"Script saved to {path} (edit it and re-run with --script-file)")
        return script

    def build_visuals(self, script: DialogueScript, line_audio, duration: float):
        """Render every visual to a PNG card and time it to its line.

        A card stays up until the next one starts. Highlights reuse the most
        recent code snippet and swap in place (no slide), so it reads as the
        highlight moving down the code.
        """
        from services.dialogue_video import VisualCue

        cards = []          # (line_index, path, animate)
        last_code = None    # (code, lang) for highlight visuals
        for v in script.visuals:
            if v.line_index >= len(line_audio):
                continue
            if v.kind == "code":
                last_code = (v.content, v.lang)
            path = self._render_visual(v, last_code, script.topic, script.lines[v.line_index].text)
            if path:
                cards.append((v.line_index, path, v.kind != "highlight"))

        cues = []
        for k, (li, path, animate) in enumerate(cards):
            start = 0.0 if k == 0 else line_audio[li].start  # first card is up from frame one
            end = line_audio[cards[k + 1][0]].start if k + 1 < len(cards) else duration
            cues.append(VisualCue(start, end, path, animate))
        log.info(f"{len(cues)} visual cards ready.")
        return cues

    def _render_visual(self, v, last_code, topic: str, context: str = "") -> Optional[str]:
        from services import visual_cards

        out_dir = os.path.join(settings.TEMP_DIR, "cards")
        if v.kind == "code":
            return visual_cards.code_card(v.content, v.lang, out_dir)
        if v.kind == "highlight":
            if not last_code:
                return None
            code, lang = last_code
            return visual_cards.code_card(code, lang, out_dir, parse_line_numbers(v.content))
        if v.kind == "keypoint":
            return visual_cards.keypoint_card(v.content, out_dir)
        if v.kind == "flow":
            return visual_cards.flow_card(v.content.splitlines(), v.caption, out_dir)
        if v.kind == "layers":
            return visual_cards.layers_card(v.content.splitlines(), v.caption, out_dir)

        # image: fall back to a keypoint card so the screen never goes stale
        if settings.IMAGE_OVERLAY_ENABLED and not self.drawn_visuals_only:
            log.info(f"Image: '{v.content}'")
            path = self.images.get_visual_card(v.content, v.caption, topic, context)
            if path:
                return path
        fallback = v.caption or v.content.title()
        log.warning(f"(no image for '{v.content}', showing keypoint '{fallback}')")
        return visual_cards.keypoint_card(fallback, out_dir)

    def generate_reel(
        self,
        topic: Optional[str] = None,
        cast: Optional[List[str]] = None,
        theme: str = "minecraft",
        output_path: Optional[str] = None,
        lines: int = 14,
        script: Optional[DialogueScript] = None,
        preview: bool = False,
    ) -> str:
        """Run the whole pipeline. preview=True skips TTS (silent audio, estimated
        timings) so layout and visuals can be checked in seconds."""
        from services.dialogue_video import DialogueVideoRenderer

        timer = StageTimer()
        with timer("script"):
            if script is None:
                if not topic:
                    raise ValueError("Either a topic or a script is required.")
                log.info("Step 1/4: writing the conversation")
                script = self.write_script(topic, cast or ["michael", "dwight"], lines)
            else:
                log.info("Step 1/4: using the provided script")
        log.info("Script:\n%s", script.pretty())

        audio_path = os.path.join(settings.TEMP_DIR, "dialogue.wav")
        with timer("voice"):
            if preview:
                from services.dialogue_audio import silent_preview
                log.warning("Step 2/4: PREVIEW - skipping TTS, estimating timings")
                audio = silent_preview(script.lines, audio_path)
            else:
                log.info("Step 2/4: voicing the dialogue")
                audio = self.voice.generate_dialogue(script.lines, audio_path)

        with timer("visuals"):
            log.info("Step 3/4: preparing visuals")
            cues = self.build_visuals(script, audio.lines, audio.duration)

        if output_path is None:
            suffix = "_preview" if preview else ""
            output_path = os.path.join(settings.OUTPUT_DIR, f"{slugify(script.topic)}{suffix}.mp4")
        with timer("render"):
            log.info("Step 4/4: rendering")
            renderer = DialogueVideoRenderer(theme=theme, work_dir=settings.TEMP_DIR)
            final = renderer.render(audio, cues, script.title, script.cast, output_path)

        report = write_report(final, script, audio, cues, timer.seconds, preview)
        log.info(f"Reel ready in {sum(timer.seconds.values()):.0f}s: {final} (QA report: {report})")
        return final
