"""
Topic -> two-character explainer reel.

    1. DialogueWriter     LLM writes a speaker/emotion-tagged conversation + visual cues
    2. VoiceGenerator     each line voiced with its character's clone, stitched, word-timed
    3. Visuals            image cards (web search) and code cards (Pygments)
    4. Renderer           single FFmpeg pass: gameplay + cards + avatars + karaoke + audio
"""

import os
import re
import time
from typing import List, Optional

from config.settings import settings
from core.dialogue_writer import DialogueScript, DialogueWriter


def slugify(text: str, max_len: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len] or "reel"


class DialogueReelPipeline:
    """Heavy models (LLM client, TTS) are created lazily so a saved script can
    be rendered without an LLM, and a dry run never loads the TTS model."""

    def __init__(self):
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
            self._voice = VoiceGenerator()
        return self._voice

    @property
    def images(self):
        if self._images is None:
            from services.image_fetcher import ImageFetcher
            self._images = ImageFetcher(cache_dir=settings.IMAGE_CACHE_DIR)
        return self._images

    # ------------------------------------------------------------------

    def write_script(self, topic: str, cast: List[str], lines: int = 16) -> DialogueScript:
        script = self.writer.generate(
            topic, cast,
            min_lines=max(6, lines - 3), max_lines=lines + 2,
            min_words=max(60, lines * 9), max_words=lines * 15,
        )
        path = os.path.join(settings.OUTPUT_DIR, f"{slugify(topic)}_script.json")
        script.to_json(path)
        print(f"  Script saved to {path} (edit it and re-run with --script-file)")
        return script

    def build_visuals(self, script: DialogueScript, line_audio, duration: float):
        from services.dialogue_video import VisualCue
        from services.visual_cards import render_code_card

        resolved = []  # (line_index, path)
        for v in script.visuals:
            if v.line_index >= len(line_audio):
                continue
            if v.kind == "code":
                path = render_code_card(v.content, v.lang, os.path.join(settings.TEMP_DIR, "cards"))
            elif settings.IMAGE_OVERLAY_ENABLED:
                print(f"  Image: '{v.content}'")
                path = self.images.get_visual_card(v.content, script.topic)
            else:
                path = None
            if path:
                resolved.append((v.line_index, path))
            else:
                print(f"  (no visual for '{v.content[:40]}', previous card stays up)")

        cues = []
        for k, (li, path) in enumerate(resolved):
            start = line_audio[li].start
            end = line_audio[resolved[k + 1][0]].start if k + 1 < len(resolved) else duration
            cues.append(VisualCue(start, end, path))
        return cues

    def generate_reel(
        self,
        topic: Optional[str] = None,
        cast: Optional[List[str]] = None,
        theme: str = "minecraft",
        output_path: Optional[str] = None,
        lines: int = 16,
        script: Optional[DialogueScript] = None,
    ) -> str:
        from services.dialogue_video import DialogueVideoRenderer

        t0 = time.time()
        if script is None:
            if not topic:
                raise ValueError("Either a topic or a script is required.")
            print("\n> Step 1: Writing the conversation")
            script = self.write_script(topic, cast or ["michael", "dwight"], lines)
        else:
            print("\n> Step 1: Using provided script")
        print(script.pretty())

        print("\n> Step 2: Voicing the dialogue")
        audio = self.voice.generate_dialogue(
            script.lines, os.path.join(settings.TEMP_DIR, "dialogue.wav")
        )

        print("\n> Step 3: Preparing visuals")
        cues = self.build_visuals(script, audio.lines, audio.duration)

        print("\n> Step 4: Rendering")
        if output_path is None:
            output_path = os.path.join(settings.OUTPUT_DIR, f"{slugify(script.topic)}.mp4")
        renderer = DialogueVideoRenderer(theme=theme, work_dir=settings.TEMP_DIR)
        final = renderer.render(audio.path, audio.duration, audio.lines, cues, output_path, script.cast)

        print(f"\n[OK] Reel ready in {time.time() - t0:.0f}s: {final}")
        return final
