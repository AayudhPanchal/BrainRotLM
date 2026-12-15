"""
Topic -> two-character explainer reel.

    1. Script             the room SCRIPT_WRITER names (core/writers_room), or the classic writer (core/dialogue_writer.py),
                          writes a speaker/emotion-tagged conversation + visual cues
       Scene plan         each line becomes a directed beat: gestures, reactions, framing, sound
    2. VoiceGenerator     each line voiced in its character's designed voice, stitched, word-timed
    3. Visuals            drawn diagrams, code cards, generated or searched pictures
    4. Renderer           animated characters (one layer), then one FFmpeg pass:
                          gameplay + cards + characters + captions + music + sound effects

Models run one at a time on the GPU: the LLM is unloaded before the voice models load.
"""

import logging
import os
import re
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple, Union

from config.reel_style import DEFAULT_CAPTIONS, DEFAULT_LAYOUT, DEFAULT_PRESENCE
from config.settings import settings
from config.characters import DEFAULT_CAST, character, check_cast_size
from core.dialogue_writer import DialogueWriter
from core.writers_room import SmallRoom, WritersRoom
from core.scene_plan import SILENT_BEAT_SECONDS, SPOKEN_WORDS_PER_SECOND, is_silent_beat, plan_scenes, save_plan
from core.script_model import MAX_DIAGRAM_STEPS, DialogueLine, DialogueScript, parse_line_numbers
from core.reel_job import ReelJob
from core.reel_report import StageTimer, write_report
from providers.llm.factory import release_llm
from services.memory_guard import free_memory, require_free_ram
from services.spoken_numbers import say_numbers
from core.script_review import ScriptRequirements

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Card:
    line_index: int     # the card appears when this line starts
    frames: Tuple[str, ...]   # one picture, or one per step of a diagram that lights up step by step
    animate: bool       # False = swap in place (a moving code highlight)


SHORT_CARD_STEPS = 3         # rows that stay readable on the tall layout's short cards
MIN_STEP_SECONDS = 1.0       # a diagram's steps light up no faster than this
MAX_STEP_SECONDS = 1.6       # ...and no slower; the complete card then stays up
SHORTEST_SHARE_OF_DURATION = 0.85   # a script may run this much shorter than the target, never longer


def slugify(text: str, max_len: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len] or "reel"


def unused_path(path: str) -> str:
    """`path`, or a numbered version of it, so a new reel never overwrites an earlier one."""
    stem, extension = os.path.splitext(path)
    number, candidate = 1, path
    while os.path.exists(candidate):
        number += 1
        candidate = f"{stem}_{number}{extension}"
    return candidate


def lines_for_duration(seconds: float, words_per_second: float = SPOKEN_WORDS_PER_SECOND) -> int:
    """About how many dialogue lines fill a reel of `seconds`."""
    return max(6, round(seconds * words_per_second / settings.WORDS_PER_LINE))


def layout_for(cast: List[str]) -> str:
    """Tall characters need the cards kept short and high."""
    return "tall" if closing_stare(cast) else DEFAULT_LAYOUT


def closing_stare(cast: List[str]) -> Optional[DialogueLine]:
    """A cast with someone sitting on someone's head ends on the big one staring in silence."""
    hosts = [character(key).sits_on for key in cast if character(key).sits_on in cast]
    return DialogueLine(hosts[0], "deadpan", "") if hosts else None


class DialogueReelPipeline:
    """Heavy models (LLM client, TTS) are created lazily so a saved script can
    be rendered without an LLM, and a dry run never loads the TTS model."""

    def __init__(self, reuse_voices: bool = True, drawn_visuals_only: bool = False, start_fresh: bool = False,
                 voice_source: Optional[str] = None):
        self.drawn_visuals_only = drawn_visuals_only   # no pictures at all: every card is drawn
        self._skip_pictures = drawn_visuals_only       # also set when there is no memory for them
        self.generate_pictures = settings.IMAGE_SOURCE == "generate"
        self.start_fresh = start_fresh     # ignore the progress saved by an interrupted run
        self.reuse_voices = reuse_voices   # reuse cached line audio when text/voice/emotion are unchanged
        self.voice_source = voice_source or settings.VOICE_SOURCE     # "original" recordings or "designed" voices
        self._writer: Optional[DialogueWriter] = None
        self._room: Optional[Union[WritersRoom, SmallRoom]] = None
        self._voice = None
        self._images = None
        self._painter = None
        os.makedirs(settings.TEMP_DIR, exist_ok=True)
        os.makedirs(settings.OUTPUT_DIR, exist_ok=True)

    @property
    def writer(self) -> DialogueWriter:
        if self._writer is None:
            writer, reviewer = self._writer_and_reviewer()
            self._writer = DialogueWriter(writer, reviewer_llm=reviewer)
        return self._writer

    @property
    def room(self) -> Union[WritersRoom, SmallRoom]:
        """The room SCRIPT_WRITER names."""
        if self._room is None:
            writer, reviewer = self._writer_and_reviewer()
            room = SmallRoom if settings.SCRIPT_WRITER == "small_room" else WritersRoom
            self._room = room(writer, reviewer_llm=reviewer)
        return self._room

    @staticmethod
    def _writer_and_reviewer():
        """The model that writes and the model that reviews, as the settings describe them."""
        from providers.llm.factory import chat_model

        return (chat_model(thinking=settings.WRITER_THINKING),
                chat_model(temperature=settings.REVIEW_TEMPERATURE, thinking=True))

    @property
    def voice(self):
        if self._voice is None:
            from services.qwen_tts_generator import VoiceGenerator
            self._voice = VoiceGenerator(use_cache=self.reuse_voices, voice_source=self.voice_source)
        return self._voice

    @property
    def images(self):
        if self._images is None:
            from services.image_fetcher import ImageFetcher
            from services.image_vision import ImageVerifier
            self._images = ImageFetcher(cache_dir=settings.IMAGE_CACHE_DIR, judge=self._image_judge(),
                                        vision=ImageVerifier())
        return self._images

    @property
    def painter(self):
        """Local diffusion model for pictures (IMAGE_SOURCE=generate)."""
        if self._painter is None:
            from services.image_generator import ImageGenerator
            from services.image_vision import ImageVerifier
            self._painter = ImageGenerator(cache_dir=settings.IMAGE_CACHE_DIR, vision=ImageVerifier())
        return self._painter

    @staticmethod
    def _image_judge():
        """An LLM that checks image titles, or None (keyword ranking only) if no LLM is set up."""
        from providers.llm.factory import chat_model
        from services.image_judge import ImageJudge
        try:
            return ImageJudge(chat_model(temperature=0.0))
        except Exception as e:
            log.warning(f"Image judge disabled ({e})")
            return None

    # ------------------------------------------------------------------

    def requirements_for(self, duration: float, cast: List[str]) -> ScriptRequirements:
        """Script targets for a reel of about `duration` seconds (~one visual per two lines).
        The word budget comes from the voices' measured pace, so the reel lands on time."""
        pace = sum(character(key).words_per_second for key in cast) / len(cast)
        if closing_stare(cast):
            duration -= SILENT_BEAT_SECONDS
        lines = lines_for_duration(duration, pace)
        max_words = round(duration * pace)
        return ScriptRequirements(
            allow_images=not self.drawn_visuals_only,
            generated_images=self.generate_pictures,
            max_diagram_steps=SHORT_CARD_STEPS if layout_for(cast) == "tall" else MAX_DIAGRAM_STEPS,
            min_lines=max(6, lines - 2), max_lines=lines + 4,
            min_words=round(max_words * SHORTEST_SHARE_OF_DURATION), max_words=max_words,
            min_visuals=max(4, lines // 2), max_visuals=lines // 2 + 4,
        )

    def write_script(self, topic: str, cast: List[str], duration: float = 45) -> DialogueScript:
        check_cast_size(cast)
        job = self._job(topic, cast, duration)
        script = job.saved_script()
        if script:
            log.info("Continuing an interrupted reel: its script is already written")
            return script
        script = self._write_new_script(topic, cast, self.requirements_for(duration, cast), job)
        stare = closing_stare(cast)
        if stare:
            script.lines.append(stare)
        job.save_script(script)
        path = unused_path(os.path.join(settings.OUTPUT_DIR, f"{slugify(topic)}_script.json"))
        script.to_json(path)
        log.info(f"Script saved to {path} (edit it and re-run with --script-file)")
        return script

    def _write_new_script(self, topic: str, cast: List[str], req: ScriptRequirements, job: ReelJob) -> DialogueScript:
        if settings.SCRIPT_WRITER != "classic":
            return self.room.write(topic, cast, req, progress_file=job.room_progress)
        draft = job.saved_draft()
        if draft:
            log.info("Continuing an interrupted reel: picking up its last draft")
        return self.writer.generate(topic, cast, req, saved_draft=draft, save_draft=job.save_draft)

    def _job(self, topic: str, cast: List[str], duration: float) -> ReelJob:
        request = {"topic": topic, "cast": cast, "duration": duration, "model": settings.llm_model,
                   "writer": settings.SCRIPT_WRITER,
                   "drawn_visuals_only": self.drawn_visuals_only, "images": settings.IMAGE_SOURCE}
        job = ReelJob(os.path.join(settings.TEMP_DIR, "jobs"), slugify(topic), request)
        if self.start_fresh:
            job.start_over()
        return job

    def build_visuals(self, script: DialogueScript, line_audio, duration: float):
        """Render every visual to a PNG card and time it to its line."""
        return self.time_cards(self.render_cards(script), line_audio, duration)

    def _can_paint(self) -> bool:
        """Whether the picture model fits in memory; checked once per reel, while the GPU is free."""
        from services.memory_guard import PICTURE_MODEL_GB, has_room_for
        return has_room_for("painted pictures", PICTURE_MODEL_GB)

    def render_cards(self, script: DialogueScript) -> List[Card]:
        """Every visual as a PNG card, in order. Highlights reuse the most recent code
        snippet and swap in place (no slide), so it reads as the highlight moving down the code."""
        if self.generate_pictures and not self._skip_pictures:
            self.painter.pictures([v.content for v in script.visuals if v.kind == "image"])     # all in one go
        cards = []
        last_code = None    # (code, lang) for highlight visuals
        for v in script.visuals:
            if v.line_index >= len(script.lines):
                continue
            if v.kind == "code":
                last_code = (v.content, v.lang)
            frames = self._card_frames(v, last_code, script.topic, script.lines[v.line_index].text)
            if frames:
                cards.append(Card(v.line_index, frames, animate=v.kind != "highlight"))
        log.info(f"{len(cards)} visual cards ready.")
        return cards

    @staticmethod
    def time_cards(cards: List[Card], line_audio, duration: float):
        """Each card appears when its line starts and stays until the next card (the first from frame one).
        A diagram's steps share that time, each lit for at least MIN_STEP_SECONDS. A silent stare clears
        the screen."""
        from services.dialogue_video import VisualCue

        stares = [line.start for line in line_audio if is_silent_beat(line)]
        cues = []
        for k, card in enumerate(cards):
            start = 0.0 if k == 0 else line_audio[card.line_index].start
            end = line_audio[cards[k + 1].line_index].start if k + 1 < len(cards) else duration
            end = min([end, *(stare for stare in stares if stare > start)])
            frames = card.frames
            if (end - start) / len(frames) < MIN_STEP_SECONDS:
                frames = frames[-1:]
            step = min(MAX_STEP_SECONDS, (end - start) / len(frames))
            for i, path in enumerate(frames):
                slides_in = card.animate and i == 0
                is_last = i == len(frames) - 1
                cues.append(VisualCue(start + i * step, end if is_last else start + (i + 1) * step, path, slides_in))
        return cues

    def _card_frames(self, v, last_code, topic: str, context: str) -> Tuple[str, ...]:
        """The pictures of one visual. The last one is always the complete card."""
        from services import visual_cards

        draw_diagram = {"flow": visual_cards.flow_card, "layers": visual_cards.layers_card}.get(v.kind)
        steps = v.content.splitlines()
        lit = ()
        out_dir = os.path.join(settings.TEMP_DIR, "cards")
        if v.kind == "icons":
            lit = tuple(visual_cards.icons_card(steps, out_dir, shown) for shown in range(1, len(steps)))
        if draw_diagram:
            lit = tuple(draw_diagram(steps, v.caption, out_dir, active) for active in range(len(steps)))
        complete = self._render_visual(v, last_code, topic, context)
        return (*lit, complete) if complete else lit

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
        if v.kind == "chat":
            return visual_cards.chat_card(v.content.splitlines(), out_dir)
        if v.kind == "icons":
            return visual_cards.icons_card(v.content.splitlines(), out_dir)
        if v.kind == "flow":
            return visual_cards.flow_card(v.content.splitlines(), v.caption, out_dir)
        if v.kind == "layers":
            return visual_cards.layers_card(v.content.splitlines(), v.caption, out_dir)

        # image: fall back to a keypoint card so the screen never goes stale
        if not self._skip_pictures:
            path = self._picture_card(v, topic, context, out_dir)
            if path:
                return path
        fallback = v.caption or v.content.title()
        log.warning(f"(no image for '{v.content}', showing keypoint '{fallback}')")
        return visual_cards.keypoint_card(fallback, out_dir)

    def _picture_card(self, v, topic: str, context: str, out_dir: str) -> Optional[str]:
        from services import visual_cards

        log.info(f"Image: '{v.content}'")
        if self.generate_pictures:
            picture = self.painter.picture(v.content)
            return visual_cards.image_card(picture, v.caption, out_dir) if picture else None
        return self.images.get_visual_card(v.content, v.caption, topic, context)

    def generate_reel(
        self,
        topic: Optional[str] = None,
        cast: Optional[List[str]] = None,
        theme: str = "minecraft",
        output_path: Optional[str] = None,
        duration: float = 45,
        script: Optional[DialogueScript] = None,
        preview: bool = False,
        layout: Optional[str] = None,
        captions: str = DEFAULT_CAPTIONS,
        presence: str = DEFAULT_PRESENCE,
    ) -> str:
        """Run the whole pipeline. preview=True skips TTS (silent audio, estimated
        timings) so layout and visuals can be checked in seconds."""
        from services.dialogue_video import DialogueVideoRenderer

        timer = StageTimer()
        if self.voice_source == "original" and not preview:     # before minutes of writing
            speakers = script.cast if script else (cast or DEFAULT_CAST)
            check_cast_size(speakers)
            check_recordings(speakers)
        wrote_script = script is None
        with timer("script"):
            script = self._script(topic, cast, duration, script)
        log.info("Script:\n%s", script.pretty())
        scenes = plan_scenes(script)
        plan_path = os.path.join(settings.OUTPUT_DIR, f"{slugify(script.topic)}_scenes.json")
        save_plan(scenes, plan_path)
        log.info(f"Scene plan saved to {plan_path}")

        if self.generate_pictures:
            release_llm()   # painting needs the GPU, and only web-image search still uses the LLM
            needs_pictures = any(visual.kind == "image" for visual in script.visuals)
            if needs_pictures and not self._skip_pictures and not self._can_paint():
                self._skip_pictures = True
        self._between_stages("visuals", preview)
        with timer("visuals"):
            log.info("Step 2/4: preparing visuals")
            cards = self.render_cards(script)
        release_llm()   # the LLM's VRAM is needed by the voice models

        self._between_stages("voice", preview)
        with timer("voice"):
            audio = self._voice_track(script, preview)
        cues = self.time_cards(cards, audio.lines, audio.duration)

        output_path = output_path or self._default_output_path(script, preview)
        self._between_stages("render", preview)
        with timer("render"):
            log.info("Step 4/4: rendering")
            renderer = DialogueVideoRenderer(theme=theme, work_dir=settings.TEMP_DIR,
                                             layout=layout or layout_for(script.cast), captions=captions, presence=presence)
            final = renderer.render(audio, cues, script.title, script.cast, output_path, scenes)

        if wrote_script and not preview:
            self._job(topic, cast or DEFAULT_CAST, duration).start_over()     # finished: nothing left to resume
        report = write_report(final, script, audio, cues, timer.seconds, preview)
        log.info(f"Reel ready in {sum(timer.seconds.values()):.0f}s: {final} (QA report: {report})")
        return final

    def _script(self, topic: Optional[str], cast: Optional[List[str]], duration: float,
                script: Optional[DialogueScript]) -> DialogueScript:
        if script is not None:
            check_cast_size(script.cast)
            log.info("Step 1/4: using the provided script")
            return script
        if not topic:
            raise ValueError("Either a topic or a script is required.")
        log.info("Step 1/4: writing the conversation")
        return self.write_script(topic, cast or DEFAULT_CAST, duration)

    def _voice_track(self, script: DialogueScript, preview: bool):
        """The dialogue track. Numbers are voiced as words (cards keep their digits), so the
        captions show what is said and the speech check hears every digit."""
        audio_path = os.path.join(settings.TEMP_DIR, "dialogue.wav")
        lines = [replace(line, text=say_numbers(line.text)) for line in script.lines]
        if preview:
            from services.dialogue_audio import silent_preview
            log.warning("Step 3/4: PREVIEW - skipping TTS, estimating timings")
            return silent_preview(lines, audio_path)
        log.info("Step 3/4: voicing the dialogue")
        if self.voice_source == "original":
            self._prepare_recordings(script.cast)
        else:
            from services.voice_design import ensure_voices
            ensure_voices(script.cast)
        return self.voice.generate_dialogue(lines, audio_path)

    @staticmethod
    def _prepare_recordings(cast: List[str]) -> None:
        """Turn the recordings of cast members not prepared yet into reference clips (services/voice_prep.py)."""
        from services.original_voices import needing_preparation
        from services.voice_prep import prepare

        for voice in needing_preparation(cast):
            prepare(voice)
            free_memory()

    @staticmethod
    def _between_stages(stage: str, preview: bool) -> None:
        """The last stage's models are gone: free their memory, and stop if too little RAM is left
        (a preview loads no models)."""
        free_memory()
        if not preview:
            require_free_ram(stage)

    @staticmethod
    def _default_output_path(script: DialogueScript, preview: bool) -> str:
        suffix = "_preview" if preview else ""
        return unused_path(os.path.join(settings.OUTPUT_DIR, f"{slugify(script.topic)}{suffix}.mp4"))


def check_recordings(cast: List[str]) -> None:
    """With --voice-source original every cast member speaks only in its own recorded voice, so each needs one."""
    from services.original_voices import MissingRecordings, has_recording

    missing = [voice for voice in cast if not has_recording(voice)]
    if missing:
        raise MissingRecordings(f"No recording for {', '.join(missing)} in {settings.ORIGINALS_DIR}: add "
                                f"<name>.wav there, or use --voice-source designed.")


def generate_video(topic: str, characters: Optional[List[str]] = None, duration: float = 45,
                   theme: str = "minecraft", layout: Optional[str] = None, captions: str = DEFAULT_CAPTIONS,
                   output_path: Optional[str] = None, presence: str = DEFAULT_PRESENCE) -> str:
    """Topic in, finished 1080x1920 reel out (path to the MP4). Everything runs locally.

        generate_video("How does ChatGPT actually work?", characters=["michael", "dwight"], duration=45)
    """
    pipeline = DialogueReelPipeline()
    return pipeline.generate_reel(topic=topic, cast=characters or DEFAULT_CAST, duration=duration,
                                  theme=theme, layout=layout, captions=captions, output_path=output_path,
                                  presence=presence)
