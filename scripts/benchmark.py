#!/usr/bin/env python3
"""
Measures how well the pipeline's quality checks work. Results go to docs/benchmark.json.

    python scripts/benchmark.py speech     does the Whisper check catch bad recordings?
    python scripts/benchmark.py review     how much do revisions improve a draft? (from run logs)
    python scripts/benchmark.py clip       does CLIP tell explanatory figures from other pictures?
    python scripts/benchmark.py speaker    do voiced lines sound like their character? (ECAPA similarity)
    python scripts/benchmark.py facts      does the fact checker catch planted errors? (slow: local LLM)

speech: takes finished lines from the voice cache, damages copies of them in known ways, and
counts how many the check rejects. The undamaged lines already passed this check once, so
their false-alarm rate is a floor, not an independent estimate.

clip: the figures are cached search results, whose file names say what was searched for; the other pictures are frames of
gameplay. Figures downloaded since the check existed already passed it once, so the same caution applies.

speaker: every line voiced for a saved script, compared with its character's reference clip by an
independent ECAPA speaker model (SpeechBrain, CPU), and with the other characters' clips as a baseline.

facts: each case in tests/data/fact_cases.json is a correct explanation and the same one with an
error planted. Progress is saved after every case, so an interrupted run continues.
"""

import argparse
import json
import pathlib
import random
import re
import sys
from typing import Callable, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RESULTS = ROOT / "docs" / "benchmark.json"
SEED = 11
LINES = 100
MIN_WORDS = 8            # shorter lines may miss two words by design
DAMAGED_SHARE = 0.4      # of the line's length


# --- speech -----------------------------------------------------------------------

def _cached_lines(count: int) -> List[Tuple[str, np.ndarray, int]]:
    """(text, audio, sample rate) of distinct finished lines from the voice cache."""
    import soundfile as sf

    lines = {}
    for meta in sorted((ROOT / "temp_files" / "line_cache").glob("*.json")):
        words = json.loads(meta.read_text(encoding="utf-8"))["words"]
        text = " ".join(word["word"] for word in words)
        if len(words) >= MIN_WORDS and text not in lines and meta.with_suffix(".wav").is_file():
            audio, sr = sf.read(meta.with_suffix(".wav"), dtype="float32")
            lines[text] = (text, audio, sr)
    picked = list(lines.values())
    random.Random(SEED).shuffle(picked)
    return picked[:count]


def _middle(audio: np.ndarray) -> Tuple[int, int]:
    edge = int(len(audio) * (1 - DAMAGED_SHARE) / 2)
    return edge, len(audio) - edge


def _words_missing(audio: np.ndarray) -> np.ndarray:
    start, end = _middle(audio)
    return np.concatenate([audio[:start], audio[end:]])


def _garbled(audio: np.ndarray) -> np.ndarray:
    start, end = _middle(audio)
    damaged = audio.copy()
    damaged[start:end] = damaged[start:end][::-1]
    return damaged


def _cut_short(audio: np.ndarray) -> np.ndarray:
    return audio[:int(len(audio) * (1 - DAMAGED_SHARE))]


def _accepted(text: str, audio: np.ndarray, sr: int) -> bool:
    """The pipeline's own rule for "enough of the words were heard"."""
    from services import word_aligner
    from services.qwen_tts_generator import Take

    words, heard = word_aligner.best_alignment(text, audio, sr)
    return Take(audio, words, heard, rate=0.0, artifact_db=0.0).heard_enough


def benchmark_speech() -> Dict:
    lines = _cached_lines(LINES)
    damage: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "words missing": _words_missing, "garbled": _garbled, "cut short": _cut_short}
    caught = {name: 0 for name in [*damage, "wrong line"]}
    false_alarms = 0
    for index, (text, audio, sr) in enumerate(lines):
        false_alarms += not _accepted(text, audio, sr)
        for name, spoil in damage.items():
            caught[name] += not _accepted(text, spoil(audio), sr)
        _, other_audio, other_sr = lines[(index + 1) % len(lines)]
        caught["wrong line"] += not _accepted(text, other_audio, other_sr)
        if (index + 1) % 25 == 0:
            print(f"  {index + 1}/{len(lines)} lines")
    total = len(lines) * len(caught)
    return {"lines": len(lines), "bad_recordings": total, "caught": caught,
            "caught_share": round(sum(caught.values()) / max(1, total), 3), "false_alarms": false_alarms}


# --- review -----------------------------------------------------------------------

_STAGE = re.compile(r"(Draft|Revision \d+): (\d+) lines, (\d+) words, (\d+) visuals, (\d+) issue\(s\)")


def benchmark_review() -> Dict:
    """Issues in each logged first draft against the best version its revisions reached."""
    runs = []
    for path in sorted((ROOT / "scratch").glob("*.log")):
        for stage, *_, issues in _STAGE.findall(path.read_text(encoding="utf-8", errors="replace")):
            if stage == "Draft":
                runs.append({"log": path.name, "issues": []})
            if runs and runs[-1]["log"] == path.name:
                runs[-1]["issues"].append(int(issues))
    revised = [run for run in runs if len(run["issues"]) > 1]
    first, best = [run["issues"][0] for run in revised], [min(run["issues"]) for run in revised]
    return {"runs": len(runs), "revised_runs": len(revised),
            "mean_issues_in_draft": round(float(np.mean(first)), 2) if first else None,
            "mean_issues_in_best": round(float(np.mean(best)), 2) if best else None,
            "improved": sum(b < f for f, b in zip(first, best)), "reached_zero": sum(b == 0 for b in best)}


# --- clip -------------------------------------------------------------------------

GAMEPLAY_FRAMES = 40


def benchmark_clip() -> Dict:
    from services.image_vision import MIN_CONCEPT_PROBABILITY, ImageVerifier

    verifier = ImageVerifier()
    figures = [path.with_suffix("") for path in sorted((ROOT / "public" / "media" / "images").glob("content_*.json"))]
    figures = [(path, path.stem.removeprefix("content_").replace("_", " ")) for path in figures if path.is_file()]
    accepted = sum(verifier.concept_probability(str(path), concept) >= MIN_CONCEPT_PROBABILITY for path, concept in figures)
    concepts = [concept for _, concept in figures]
    rejected = sum(verifier.concept_probability(str(path), concepts[i % len(concepts)]) < MIN_CONCEPT_PROBABILITY
                   for i, path in enumerate(_gameplay_frames()))
    return {"figures": len(figures), "figures_accepted": accepted,
            "other_pictures": GAMEPLAY_FRAMES, "others_rejected": rejected}


def _gameplay_frames() -> List[pathlib.Path]:
    from PIL import Image

    from services.ffmpeg_utils import frame_at, media_duration

    video = str(ROOT / "public" / "media" / "videos" / "minecraft.mp4")
    folder = ROOT / "temp_files" / "benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    length, paths = media_duration(video), []
    for i in range(GAMEPLAY_FRAMES):
        path = folder / f"frame_{i}.png"
        Image.fromarray(frame_at(video, length * (i + 0.5) / GAMEPLAY_FRAMES, width=640, height=360)).save(path)
        paths.append(path)
    return paths


# --- facts ------------------------------------------------------------------------

EXPLAINER_LINE = 2


def benchmark_facts() -> Dict:
    from core.fact_check import FactChecker
    from providers.llm.factory import chat_model

    checker = FactChecker(chat_model(temperature=0.2, thinking=True))
    cases = json.loads((ROOT / "tests" / "data" / "fact_cases.json").read_text(encoding="utf-8"))
    progress_file = ROOT / "temp_files" / "benchmark_facts.json"
    progress = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.is_file() else {}
    for case in cases:
        if case["topic"] in progress:
            continue
        progress[case["topic"]] = {kind: checker.find_problems(_script(case["topic"], case[kind])) for kind in ("right", "wrong")}
        progress_file.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        print(f"  {len(progress)}/{len(cases)} {case['topic']}", flush=True)
    caught = [topic for topic, found in progress.items() if any(_points_at_the_explainer(f) for f in found["wrong"])]
    return {"cases": len(progress), "caught": len(caught), "missed": sorted(set(progress) - set(caught)),
            "false_alarms": sum(bool(found["right"]) for found in progress.values())}


def _script(topic: str, explanation: str):
    from core.script_model import DialogueLine, DialogueScript

    return DialogueScript(topic, ["gull", "stone"], topic, [
        DialogueLine("gull", "confused", f"So what's the deal with this: {topic}?"),
        DialogueLine("stone", "deadpan", explanation)])


def _points_at_the_explainer(finding: str) -> bool:
    return re.search(rf"LINE\s*{EXPLAINER_LINE}\b", finding, re.I) is not None


# --- speaker ----------------------------------------------------------------------

ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"     # an independent judge: not the TTS model's own encoder


def benchmark_speaker() -> Dict:
    """How much each voiced line sounds like its character's reference clip (ECAPA cosine similarity),
    against how much it sounds like the other characters' clips."""
    from config.characters import character

    embed = _ecapa()
    lines = [(voice, embed(wav)) for voice, wav in _voiced_lines()]
    voices = sorted({voice for voice, _ in lines})
    references = {voice: embed(character(voice).voice_path) for voice in voices}
    per_voice = {}
    for voice in voices:
        own = [_cosine(line, references[voice]) for v, line in lines if v == voice]
        others = [_cosine(line, references[o]) for v, line in lines if v == voice for o in voices if o != voice]
        per_voice[voice] = {"lines": len(own), "mean": _round(np.mean(own)), "p5": _round(np.percentile(own, 5)),
                            "min": _round(min(own)), "mean_to_other_voices": _round(np.mean(others)) if others else None}
    closest_is_own = [max(references, key=lambda o: _cosine(line, references[o])) == v for v, line in lines]
    return {"model": ECAPA_MODEL, "lines": len(lines), "voices": per_voice,
            "mean_own": _round(np.mean([_cosine(line, references[v]) for v, line in lines])),
            "closest_reference_is_own": _round(np.mean(closest_is_own))}


def _voiced_lines() -> List[Tuple[str, pathlib.Path]]:
    """(voice, cached wav) of every distinct line of every saved script whose audio is in the voice cache.
    The cache key is recomputed from the script exactly as the voice generator computes it."""
    from core.script_model import DialogueScript
    from services.line_cache import LineCache
    from services.qwen_tts_generator import VoiceGenerator

    cache = ROOT / "temp_files" / "line_cache"
    scripts = [*(ROOT / "outputs").glob("*_script*.json"), *(ROOT / "temp_files" / "jobs").glob("*/script.json")]
    found = {}
    for path in scripts:
        for line in DialogueScript.from_json(str(path)).lines:
            try:
                key = LineCache.key(line.text, line.speaker, line.emotion, VoiceGenerator._reference_id(line.speaker))
            except (FileNotFoundError, KeyError):
                continue            # a character without a voice clip any more
            if (cache / f"{key}.wav").is_file():
                found[key] = (line.speaker, cache / f"{key}.wav")
    return sorted(found.values())


def _ecapa() -> Callable[[object], np.ndarray]:
    """path -> speaker embedding, on the CPU so it never competes with the voice models for VRAM."""
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    model = EncoderClassifier.from_hparams(source=ECAPA_MODEL, savedir=str(ROOT / "temp_files" / "ecapa"),
                                           run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)

    def embed(path) -> np.ndarray:
        audio, sr = _mono(path)
        wave = torchaudio.functional.resample(torch.from_numpy(audio)[None], sr, 16000)
        with torch.no_grad():
            return model.encode_batch(wave).squeeze().numpy()
    return embed


def _mono(path) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    return (audio.mean(axis=1) if audio.ndim > 1 else audio), sr


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _round(value) -> float:
    return round(float(value), 3)


# ----------------------------------------------------------------------------------

BENCHMARKS = {"speech": benchmark_speech, "review": benchmark_review, "clip": benchmark_clip, "facts": benchmark_facts,
              "speaker": benchmark_speaker}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", choices=list(BENCHMARKS))
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.is_file() else {}
    for name in parser.parse_args().names:
        results[name] = BENCHMARKS[name]()
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")      # saved after each one
        print(name, json.dumps(results[name], indent=2))


if __name__ == "__main__":
    main()
