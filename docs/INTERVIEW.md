# Interview sheet: BrainRotLM

Private notes. Every number here comes from `docs/benchmark.json` or a reel's `.report.json`.

## The 30-second version

"You give it a topic and it produces a finished vertical video. A local LLM drafts a script, rule-based
checks and a separate fact-check prompt review it, and it revises. Qwen3-TTS voices each line and Whisper listens
back, so bad takes are recorded again. FFmpeg renders the result. The interesting part wasn't generating things.
It was getting unreliable models to check each other, on a laptop with 6 GB of video memory."

## The claims, and where they live

| Resume claim | Code | Evidence |
|---|---|---|
| Draft, review, revise | `core/writers_room/room.py`, `core/script_review.py` | ablation A6, 12 scripts: 5.67 rule issues in the first draft, 3.25 in the final script |
| Fact checking | `core/fact_check.py`, `core/targeted_fixes.py` | `scripts/benchmark.py facts` 12 of 12 planted errors caught, 0 false alarms on 12 correct versions; small set, obvious errors |
| Speech verified by Whisper | `services/word_aligner.py`, `services/qwen_tts_generator.py` | 384 of 400 damaged recordings caught (96%) |
| CLIP-ranked visuals | `services/image_vision.py`, `services/image_generator.py` | 83 of 83 sorted correctly, on an easy test |
| FFmpeg rendering | `services/dialogue_video.py` | 1080x1920, 30 fps, about -14 LUFS |
| LangChain, Groq | `providers/llm/factory.py` | local by default; `LLM_PROVIDER=groq` for cloud |

## Three stories worth telling

**1. Rewriting the whole script made it worse.** Asking the LLM to fix one problem meant regenerating everything, and it
broke something else: three revisions in a row left the same fault. I switched to targeted fixes, where only the flagged line
changes, and a fix is kept only if no new problem appears.

**2. The fact checker cried wolf.** On one reel it reported 12 problems, and none was real. Four were the character's
deliberate wrong guesses and four were analogies. I marked which lines are deliberate and let the model reason first. On the next
reel it found exactly one problem, and it was real.

**3. Everything had to share 6 GB.** The script model alone is about 9 GB. The models take turns: load, run, unload. Finished
lines are cached, so changing one line only re-voices that line.

## Hard questions

**How do you know Whisper is right?** I don't fully. It mishears jargon, so I compare how words sound, not just how they are
spelled, and I prime a second pass with the line's technical terms. I tested it by damaging good audio in four ways.

**Isn't your 0% false-alarm rate too good?** Yes. Those lines had already passed the check once, so it isn't independent.

**Does CLIP pick the right diagram?** No. It can tell a diagram from a photo, but it can't read labels. That is why
processes and hierarchies are drawn from the script's own text, with no image model involved.

**An LLM checking an LLM? Don't they share blind spots?** Yes, especially here, where the same model writes and reviews. The reviewer
gets a different prompt and reasons first. A different model, or looking facts up, would be better.

**Is the issue count a fair measure of quality?** Only partly. It counts rule violations. It says nothing about whether a script
is funny, and the logged runs mix models and versions of the rules.

**Why LangChain?** One interface, so the local and cloud models are interchangeable. It isn't doing anything clever here.

**Does it work on any topic?** I've drafted scripts on about 20 computer-science topics. Most of the finished reels I kept are on fewer.

**What would you do next?** Check facts against sources, and test with real viewers.

## Say honestly

- The best recent scripts (cookies, incognito, battery, phone) were written by hand with AI help, not by the local model.
  Don't show them as examples of its writing. The ChatGPT, DNS and Wi-Fi scripts are the model's own.
- I built this with an AI coding assistant. Be ready to explain any file in the table above.
