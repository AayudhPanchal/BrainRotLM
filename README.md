# BrainRotLM

Type in a computer-science topic, get back a finished short-form explainer reel (9:16,
Instagram/TikTok ready): two characters from *The Office* talk the topic through in
cloned voices, over gameplay footage, with diagrams, code walkthroughs, key takeaways and
word-by-word karaoke subtitles.

```bash
python main.py --topic "How DNS works"
```

## Quick start

1. **Install** (Python 3.11, NVIDIA GPU with ~6 GB VRAM for the TTS model):
   ```bash
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
   FFmpeg is used from `PATH` if present, otherwise the binary bundled with `imageio-ffmpeg`.
2. **Configure** `.env`:
   ```env
   ENV=LOCAL
   LLM_PROVIDER=groq          # recommended: openai/gpt-oss-120b on Groq writes the best scripts
   GROQ_API_KEY=your_key
   ```
3. **Media** (not in git): gameplay in `public/media/videos/` (`minecraft.mp4`, `surfers.mp4`;
   the `fractal` and `aurora` themes are generated and need no footage),
   reference voices + avatars in `public/media/voices/` and `public/media/avatars/`.

## Usage

```bash
python main.py --topic "Virtual memory and paging" --cast jim,dwight   # first cast member asks, the rest explain
python main.py --topic "Two Sum LeetCode problem" --theme subway_surfers
python main.py --topic "Recursion" --theme fractal                       # generated background, no footage needed
python main.py --topic "Binary search" --dry-run                        # write + print the script only
python main.py --script-file outputs/binary_search_script.json --preview # check visuals in ~30 s (no TTS)
python main.py --script-file outputs/binary_search_script.json          # full render of an edited script
python main.py --topic "Garbage collection" --cast dwight             # one narrator (monologue)
python main.py --topic "Virtual memory" --drawn-visuals-only             # no web images: every card is drawn
python main.py --list                                                   # voices, themes, cast
```

Every run writes, to `outputs/`:

| file | what |
|---|---|
| `<topic>_script.json` | the script — edit it and re-render with `--script-file` |
| `<topic>.mp4` | the reel (1080x1920, 30 fps, AAC stereo, -14 LUFS) |
| `<topic>.report.json` | QA report: per-line takes, words heard, pace, noise; visual schedule; warnings |

Logging: `-V` for debug output, `-q` for warnings only.

Voiced lines are cached (`temp_files/line_cache`): editing one line of a script, or re-running
after an error, only re-voices what changed. `--fresh-voices` ignores the cache. A typical 14-line
reel takes about 5 minutes on an RTX 3060 laptop GPU and about 30 s to re-render once cached.

## How it works

```text
topic ─▶ write ─▶ review ⟲ revise ─▶ voice ─▶ visuals ─▶ render ─▶ reel + QA report
```

1. **Write** (`core/dialogue_writer.py`) — one LLM call produces speaker/emotion-tagged lines and a
   visual roughly every two lines. Any CS topic works: algorithms, systems, networking, databases, ML…
2. **Review & revise** (`core/script_review.py`, `core/fact_check.py`) — deterministic checks for length, visual pacing,
   stub or invalid code (Python is syntax-checked), highlight ranges that don't exist and monotone
   delivery, then an independent technical fact check. Problems go back to the LLM as editor's
   notes; the best version wins.
3. **Voice** (`services/qwen_tts_generator.py`, `services/audio_cleanup.py`) — Qwen3-TTS voice clones.
   References are trimmed to their most natural-paced 30 s, denoised and padded. Lines sharing a
   voice and energy tier are voiced in batches of 4; every take is denoised and checked by Whisper
   (all words, allowing homophones and spelled-out numbers? natural pace? nothing loud in the
   pauses?) and failing lines are retaken together, up to 4×. Then pauses are softened, over-fast
   lines gently slowed and loudness matched.
4. **Visuals** (`services/visual_cards.py`, `services/image_ranking.py`) — image search results
   are ranked by relevance; watermarked stock sites, unrelated pictures and near-duplicates of an
   image already in the reel are rejected. An LLM judge checks titles against the card's concept,
   and CLIP (if its weights are cached, see requirements.txt) rejects pictures that aren't
   explanatory figures — photos, covers, memes, ads. Images are fitted uncropped into captioned cards; code
   becomes an editor window whose highlighted lines walk through the solution; keypoints become
   takeaway cards (also the fallback when no good image exists).
5. **Render** (`services/dialogue_video.py`) — one FFmpeg pass: gameplay, cards swiping in (soft
   whoosh), title header, the active speaker (alternating sides, pop-up, audio-driven lip-sync (openness
   follows the voice's loudness frame by frame; letters choose round vs open) and a head hop on every word, shake on shocked lines), karaoke subtitles in the speaker's colour, optional ducked music, loudness
   normalisation.

Visual types the LLM can use:

| type | on screen |
|---|---|
| `image` | web diagram in a card with a caption bar |
| `code` | syntax-highlighted editor window |
| `highlight` | the last code again, with the lines being discussed lit up |
| `keypoint` | big takeaway headline + bullets |
| `flow` | process diagram drawn from its steps — correct by construction |
| `layers` | hierarchy / stack drawn from its levels — correct by construction |

## Project layout

```text
main.py                     CLI
config/
  settings.py               .env settings (pydantic)
  reel_style.py             all look & feel: layout (Instagram safe zones), colours, motion, volumes
  voice_data.py             reference transcripts for the voice clones
core/
  dialogue_pipeline.py      orchestrates write → voice → visuals → render
  dialogue_writer.py        prompts + draft/review/revise loop
  script_model.py           DialogueScript data model (JSON + markup round-trip)
  script_parser.py          LLM output → DialogueScript (TTS-safe text cleaning)
  script_review.py          quality checks that drive revisions
  reel_report.py            QA report + stage timer
services/
  qwen_tts_generator.py     voice cloning with per-take QA
  audio_cleanup.py          denoise, pause gating, pace, loudness, artifact metric
  word_aligner.py           Whisper word timings aligned to the script
  dialogue_audio.py         timing data + silent preview track
  visual_cards.py           PNG cards (image, code, keypoint, title, speaker)
  image_fetcher.py          DuckDuckGo image search + caching
  image_ranking.py          picks the most relevant, usable search result (+ duplicate detection)
  image_judge.py            LLM check that a result shows the card's exact concept
  image_vision.py           CLIP check that a downloaded picture is a figure, not a photo/meme
  line_cache.py             reuse voiced lines that did not change
  subtitles.py              word-pop karaoke (ASS)
  lipsync.py                voice loudness + word letters -> mouth-shape timeline
  sound_fx.py               generated whoosh, music lookup
  dialogue_video.py         FFmpeg graph builder + renderer
providers/llm/              Groq / Ollama (factory picks one)
tests/                      unit + integration tests
```

## Customising

- **Look:** everything visual is in `config/reel_style.py` (including each avatar's mouth
  position for lip-sync — set it when adding a character).
- **Music:** drop `.mp3`/`.wav` files into `public/media/music/`; they're ducked under speech.
- **Voices:** quality depends on the reference clip — clean speech, natural pace, 20–60 s, with an
  exact transcript in `config/voice_data.py`. A noisy or rapid-fire reference shows up in every line.

## Tests

```bash
python scripts/check.py        # lint + all tests; run before every commit
```

End-to-end quality over many topics (renders each with a rotating cast, summarises the QA
reports into `outputs/evaluation.json`, exits non-zero if any reel fails or has an
unshippable line):

```bash
python scripts/evaluate.py "How DNS works" "Binary search" "How a mutex works"
python scripts/evaluate.py --file topics.txt --preview   # fast visual-only pass
```

LLM budget: each reel makes ~5-10 calls (draft, revisions, fact check, image judge), roughly
15-20k tokens with `gpt-oss-120b`. Groq's free tier allows 200k tokens/day, i.e. about 10
reels; rate limits are waited out automatically when short, otherwise the run stops with a
clear message (voice lines stay cached).

No GPU or network needed (one test renders a 5 s reel with FFmpeg). The TTS and LLM stages are
exercised end to end by a real run; check the `.report.json` for regressions.
