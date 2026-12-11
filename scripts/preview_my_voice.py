"""
Hear a character speak in your own voice, before changing anything.

Record yourself reading the character's passage, in character, and pass in the file (WAV, MP3 or
M4A). A few sample lines are spoken in your voice. The reels and config/characters.py are left alone.

    python scripts/preview_my_voice.py michael                       # shows the passage to read
    python scripts/preview_my_voice.py michael my_recording.wav
    python scripts/preview_my_voice.py michael my_recording.wav --say "I am officially invisible!"
    python scripts/preview_my_voice.py dwight my_recording.wav --deepen 1      # a little lower

The result copies your energy and pace as well as your voice, so act it out.
"""

import argparse
import os
import subprocess
import sys
from dataclasses import replace
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config.characters import CHARACTERS, character  # noqa: E402
from core.script_model import DialogueLine  # noqa: E402
from services.ffmpeg_utils import ffmpeg_exe  # noqa: E402

MIN_WORDS_READ = 0.8            # of the passage: the voice comes out garbled if the words do not match
SAMPLE_LINES = [
    DialogueLine("", "excited", "I figured it out. I finally figured out how the internet works!"),
    DialogueLine("", "annoyed", "No. That is a toaster."),
    DialogueLine("", "deadpan", "Well. That explains the smoke."),
]


def as_wav(recording: str, key: str) -> str:
    """The recording converted to a mono WAV, whatever the phone saved it as."""
    wav = f"temp_files/my_voice/{key}.wav"
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", recording, "-ac", "1", "-ar", "44100", wav], check=True)
    return wav


def check_recording(wav: str, passage: str) -> None:
    """Stop early if this is not the passage, instead of making a garbled voice."""
    import soundfile as sf
    from services.word_aligner import best_alignment

    audio, sample_rate = sf.read(wav, dtype="float32")
    _, words_read = best_alignment(passage, audio, sample_rate)
    print(f"Heard {words_read:.0%} of the passage.")
    if words_read < MIN_WORDS_READ:
        raise SystemExit(f"That is too little. The recording must be you reading this passage:\n\n{passage}")


def speak(key: str, wav: str, passage: str, lines: List[DialogueLine], deepen: float, output: str) -> None:
    """Say the lines in the recorded voice. The character is only changed for this run."""
    from services.qwen_tts_generator import VoiceGenerator

    actor = f"my_{key}"
    voice = replace(character(key).voice, reference_wav=wav, reference_text=passage, deepen_semitones=deepen)
    CHARACTERS[actor] = replace(character(key), key=actor, voice=voice)
    VoiceGenerator(use_cache=False).generate_dialogue([replace(line, speaker=actor) for line in lines], output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key", choices=list(CHARACTERS), help="the character you are playing")
    parser.add_argument("recording", nargs="?", help="you reading the passage; leave out to see the passage")
    parser.add_argument("--say", action="append", help="a line to speak; repeat for more (default: three samples)")
    parser.add_argument("--deepen", type=float, default=0.0, help="lower the voice by this many semitones")
    parser.add_argument("--no-play", action="store_true", help="save the preview without playing it")
    args = parser.parse_args()

    passage = character(args.key).voice.sample_text
    if not args.recording:
        print(f"Record yourself reading this, in character:\n\n{passage}")
        return
    recording = os.path.abspath(args.recording)
    os.chdir(ROOT)
    wav = as_wav(recording, args.key)
    check_recording(wav, passage)

    lines = [DialogueLine("", "neutral", text) for text in args.say] if args.say else SAMPLE_LINES
    output = f"outputs/my_voice_{args.key}.wav"
    print("Making the preview. This takes a minute or two...")
    speak(args.key, wav, passage, lines, args.deepen, output)
    print(f"Done: {output}")
    if not args.no_play:
        os.startfile(os.path.abspath(output))


if __name__ == "__main__":
    main()
