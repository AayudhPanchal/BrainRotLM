# BrainRotLM

Give it a computer-science topic and it makes a finished, narrated explainer video: 1080x1920, 30 fps, ready for
Reels or TikTok. Two characters talk the topic through over gameplay, with captions, diagrams, music and sound effects.

```bash
python main.py --topic "How does cloud computing work?" --cast gull,stone
```

Everything runs on one laptop with a 6 GB GPU. Writing scripts can optionally use a cloud model (Groq).

```text
topic -> research -> outline -> draft -> rules <-> revise -> critic <-> editor -> pictures -> voices -> animation -> FFmpeg -> video + quality report
                                                                                 CLIP      Whisper
```

## The idea: models that check each other

Generative models are unreliable, so each step that generates something is followed by one that checks it.

| Step | Made by | Checked by | If it fails |
|---|---|---|---|
| Script | Qwen3-14B, from a sourced fact sheet and a checked outline (the writers' room) | rules for length, pacing, code and repetition | sent back with the faults listed, up to 3 times |
| Facts, flow, humour | Qwen3-14B | a Critic that reasons before answering and checks the facts against the fact sheet; its notes are structured output (a pydantic schema) | only the noted lines are rewritten, kept unless more is left to fix |
| Voice | Qwen3-TTS, cloned from the character's recordings | Whisper compares it with the script; ECAPA checks it sounds like the recordings | 4 takes per clip, then the next clip, then the designed voice (logged) |
| Pictures | SDXL-Turbo | CLIP scores four candidates against the description | the closest one is kept |

## Does the checking work?

`scripts/benchmark.py` measures the checks and `scripts/verify_reel.py` checks finished reels. The results are in
[docs/benchmark.json](docs/benchmark.json).

Measured on 2026-12-12 (RTX 3060 Laptop, 6 GB):

| What | Test | Result |
|---|---|---|
| Script loop | 23 logged runs with revisions | faults per script fell from **3.22 to 1.09**; 18 improved, 8 reached zero |
| Voice identity | 106 voiced lines of 8 characters, ECAPA (SpeechBrain) against each character's reference clip | mean similarity **0.721** to the own clip vs 0.12-0.27 to the others; the own clip is the closest for **106 of 106** |
| Default run (recordings, local Qwen3-14B) | "How DNS works", `michael,dwight` (`outputs/dns_original.mp4`) | 1080x1920, 30 fps, **-14.4 LUFS**, 62.3 s; 9 lines: 4 passed every check, 5 logged fallbacks. Michael 5 of 5 from his recording (1 kept with a fast pace); Dwight 0 of 4: no take reached his threshold, so the designed voice spoke |
| Same script, `--voice-source designed` | `outputs/dns_designed.mp4` | 1080x1920, 30 fps, **-14.4 LUFS**, 63.9 s; 9 of 9 lines passed every check, no fallbacks |
| Full run, Groq writing (designed voices) | `outputs/dns_groq_v2.mp4` | 1080x1920, 30 fps, -14.4 LUFS, 51.2 s, 858 s end to end; 6 of 8 lines passed every check, 2 logged as fallbacks (rescue mode) |

Measured on 2026-12-11 and not rerun since (see the end of this README):

| What | Test | Result |
|---|---|---|
| Voice | 400 recordings damaged on purpose (words cut, garbled, cut short, wrong line) | 384 caught (96%) |
| Facts | 12 explanations, each correct and with an error planted | 12 of 12 errors caught, no false alarms |
| Pictures | 43 diagrams and 40 gameplay frames | all 83 told apart |

What these numbers do not show: the planted errors are obvious ones; the picture test is easy, and CLIP cannot tell whether a
diagram is the *right* diagram; the script count covers rule violations, not whether a script is funny, and the logged runs mix
models and versions of the rules. Voice similarity is measured against the designed reference clip, so it shows that each
character keeps one consistent voice, not that it resembles anyone.

## Claim -> code

| Claim | Where it happens | Tested by |
|---|---|---|
| any CS topic -> narrated explainer video | `main.py`, `core/dialogue_pipeline.py: DialogueReelPipeline.generate_reel` | `tests/test_visuals.py` (renders a preview reel) |
| LLM writers' room (LangGraph) | `core/writers_room/room.py: WritersRoom` (research, outline, write, rules, critique, edit), `core/script_review.py: find_issues`; the three-role room is `core/writers_room/small_room.py` (`SCRIPT_WRITER=small_room`); the classic writer is `core/dialogue_writer.py` (`SCRIPT_WRITER=classic`) | `tests/test_writers_room.py`, `tests/test_small_room.py`, `tests/test_script.py`, `tests/test_script_polish.py` |
| fact checking | `core/fact_check.py: FactChecker` (structured `FactCheckVerdict`), `core/targeted_fixes.py` | `tests/test_fact_check.py`, `tests/test_targeted_fixes.py`, `benchmark.py facts` |
| Qwen3-TTS speech | `services/qwen_tts_generator.py: VoiceGenerator` (Base, cloning from `references()`), `services/voice_prep.py` (recordings -> clips), `services/voice_design.py` (VoiceDesign fallback) | `tests/test_original_voices.py`, `tests/test_voice_batching.py`, `tests/test_audio.py` |
| verified by Whisper | `services/word_aligner.py` (faster-whisper), `qwen_tts_generator.Take.ok`, plus the ECAPA speaker check (`services/speaker_check.py`); fallbacks in `core/reel_report.py: voice_fallback` | `tests/test_audio.py`, `tests/test_report.py`, `benchmark.py speech` |
| CLIP-ranked visuals | `services/image_generator.py: _most_relevant` (best of 4 SDXL-Turbo candidates), `services/image_vision.py` | `tests/test_image_vision.py`, `benchmark.py clip` |
| FFmpeg rendering | `services/dialogue_video.py`, `services/ffmpeg_utils.py` | `tests/test_visuals.py`, `scripts/verify_reel.py` |
| LangChain | `providers/llm/factory.py` (`ChatOllama`, `ChatGroq`, `structured()`), `langchain_core` messages throughout `core/` | `tests/test_llm_providers.py` |
| Groq | `factory._groq_model` (strict JSON-schema verdicts), `providers/llm/retry.py` (waits out rate limits) | `tests/test_llm_providers.py`, `tests/test_llm_retry.py` |

## Quick start

1. **Install** (Python 3.11, NVIDIA GPU with 6 GB VRAM or more, 16 GB RAM):
   ```bash
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
   FFmpeg is used from `PATH` if present, otherwise the binary bundled with `imageio-ffmpeg`.
2. **Local models** (downloaded once):
   ```bash
   ollama pull qwen3:14b                     # script writer (runs partly on CPU with 6 GB VRAM)
   python scripts/download_models.py         # Qwen3-TTS Base + VoiceDesign, Whisper, SDXL-Turbo, CLIP
   ```
   Every large file is checked against its SHA-256. If downloads stall or the connection is
   reset (a broken IPv6 route), add `--ipv4`. If `ollama pull` fails, `--writer` downloads the
   official Qwen3-14B GGUF from Hugging Face instead and imports it as `qwen3:14b` with the chat
   template in `config/ollama/qwen3.Modelfile`. The first reel with a new character also designs
   its voice once (~13 min per character on a laptop RTX 3060).
3. **Background footage** (not in git): gameplay in `public/media/videos/` (`minecraft.mp4`,
   `surfers.mp4`). The `fractal` and `aurora` themes are generated and need no footage.
   Music: your own `.mp3`/`.wav` files in `public/media/music/`; without any, a lo-fi beat is
   composed for the reel (`services/music.py`). Either way it is ducked under speech.

Optional, for `scripts/benchmark.py speaker` only: `pip install speechbrain==1.1.2`.

`.env` is optional; every setting has a local default (see `config/settings.py`), e.g.
`OLLAMA_MODEL_NAME=qwen3:14b`, `IMAGE_SOURCE=generate`. To write scripts in the cloud instead, set
`LLM_PROVIDER=groq` and `GROQ_API_KEY`. If the local model runs out of memory, lower `OLLAMA_CONTEXT_TOKENS`.

## Usage

```bash
python main.py --topic "Virtual memory and paging"                    # pick the characters from a menu
python main.py --topic "Virtual memory and paging" --cast michael,dwight   # or name them: the first asks, the second explains
python main.py --topic "Two Sum LeetCode problem" --theme subway_surfers
python main.py --topic "Recursion" --theme fractal                       # generated background, no footage needed
python main.py --topic "Binary search" --dry-run                        # write + print the script only
python main.py --script-file outputs/binary_search_script.json --preview # check visuals in ~30 s (no TTS)
python main.py --script-file outputs/binary_search_script.json          # full render of an edited script
python main.py --topic "Garbage collection" --cast stone               # one narrator (monologue)
python main.py --topic "Virtual memory" --drawn-visuals-only             # no pictures: every card is drawn
python main.py --topic "How DNS works" --layout split --captions tiktok_blast   # split-screen look
python main.py --list                                                   # characters, themes, layouts, captions
```

**Look.** `--layout classic` (default) runs gameplay across the whole frame with the cards floating
over it. `--layout split` is a split screen: a dark explainer panel on top with the title and
card, gameplay below with the characters, and captions on the seam. `--captions` picks the subtitle style:

| style | what the viewer sees |
|---|---|
| `karaoke` (default) | 3 words; the spoken word in the speaker's colour, popping larger |
| `bold_pop` | one huge word at a time that bounces in |
| `tiktok_blast` | 3 words; the spoken word on a solid box in the speaker's colour |
| `neon` | 3 words glowing in the speaker's colour; the spoken word bright, the rest dimmed |
| `impact` | meme captions in the Impact font; the spoken word in yellow |

In every style the line's key terms (words from the topic and the on-screen cards) stay in a
mint keyword colour and pop bigger when spoken.

Every run writes, to `outputs/`:

| file | what |
|---|---|
| `<topic>_script.json` | the script — edit it and re-render with `--script-file` |
| `<topic>_scenes.json` | the scene plan: gestures, reactions, framing, sound and caption emphasis per line |
| `<topic>.mp4` | the reel (1080x1920, 30 fps, AAC stereo, -14 LUFS) |
| `<topic>.report.json` | QA report: per-line takes, words heard, pace, noise; visual schedule; warnings |

Logging: `-V` for debug output, `-q` for warnings only.

All options (`python main.py --help`):

| option | what it does |
|---|---|
| `--topic`, `-t` | the CS topic to explain |
| `--cast` | one or two characters, e.g. `michael,dwight`: the first asks, the second explains; one alone narrates. Without it a menu asks |
| `--mode {dialogue,monologue}`, `--voice`, `-v` | `monologue` is shorthand for `--cast <voice>` |
| `--duration` | target length in seconds (default 45) |
| `--script-file` | render an existing script JSON, skipping the LLM |
| `--theme {minecraft,subway_surfers,fractal,aurora,island}` | background: gameplay footage, a generated fractal or aurora, or the Stone Head's painted island (`services/island.py`) |
| `--layout {classic,split,tall}` | gameplay full frame, split screen, or tall cards |
| `--captions {karaoke,bold_pop,tiktok_blast,neon,impact}` | caption style (table above) |
| `--presence {animated,plates}` | `animated`: drawn or picture characters that lip-sync and react; `plates`: animated name plates instead of figures |
| `--voice-source {original,designed}` | `original` (default): clone each character from its recordings, falling back to the designed voice per line (logged); `designed`: the voices designed from the characters' descriptions |
| `--start-fresh` | ignore the progress an interrupted run of the same reel saved |
| `--output`, `-o` | output MP4 (default `outputs/<topic>.mp4`) |
| `--dry-run` | write the script only |
| `--drawn-visuals-only` | no pictures: every card is drawn |
| `--fresh-voices` | re-voice every line instead of reusing cached takes |
| `--preview` | silent audio and estimated timings: checks visuals in seconds |
| `--list`, `-l` | characters, themes, layouts, captions |
| `--verbose`, `-V` / `--quiet`, `-q` | logging |

Environment (`.env`): `LLM_PROVIDER=groq` + `GROQ_API_KEY` to write in the cloud (`GROQ_MODEL_NAME`, default
`openai/gpt-oss-120b`); `OLLAMA_MODEL_NAME`, `OLLAMA_CONTEXT_TOKENS`; `IMAGE_SOURCE=search` for web pictures.

**Resumable.** Voiced lines are cached (`temp_files/line_cache`), so after an error or an edit to one
line only what changed is re-voiced (`--fresh-voices` ignores the cache). Generated pictures and
drawn cards are cached by content, designed voices are made once, and the script is saved before
any audio work starts.

## The cast

Leave out `--cast` and a menu asks who should be in the reel. `python main.py --list` shows the same list:

| show | characters |
|---|---|
| The Office | `michael`, `dwight`, `jim`, `pam`, `oscar`, `creed` |
| Stone Head and Seagull | `stone` (deadpan, always right), `gull` (takes everything literally) |
| Rex and Otto | `rex`, `otto` |

Pick any two, from the same show or not; one alone narrates.

Characters live in `config/characters.py`: a personality for the writer, a voice, and how they appear. Those with a picture in
`public/media/avatars/` (the Office cast) are animated from it; `config/avatars.py` says where its mouth and eyes are. `scripts/cut_out_avatar.py`
removes the green background from a new one.
**Voices.** By default (`--voice-source original`) a character with a recording in `public/media/voices/originals/<key>.wav`
is cloned from it. The recordings were made for this project by voice actors who agreed to it (docs/DECISIONS.md, D48).
`scripts/prepare_original_voices.py` turns each one into five 3-12 s reference clips in `private_refs/<key>/` (the pipeline
does this by itself the first time): the voice is separated from any background (demucs), music, laughter and other
speakers are dropped (Whisper, ECAPA), and the clearest clips of the main voice are kept with their transcripts. A cloned
take is accepted only if Whisper hears the script **and** it sounds like the recordings (ECAPA similarity at or above the
character's threshold, calibrated on held-out recordings). Every character also has a voice **designed from a text
description**: it speaks for characters without recordings, for lines no recorded clip could voice, and for everyone with
`--voice-source designed`. The QA report lists each such fallback.

**Recordings are not included.** `public/` and `private_refs/` are not in git (the actors agreed to the use of their voices,
not to publishing the recordings), and `tests/test_repo_hygiene.py` fails if either is ever tracked. Without them the
pipeline falls back to the designed voices, and says so in the report.

The Stone Head and the icons are Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji); see `assets/emoji/`.

**Adding a character** is one `Character(...)` entry, listed under its show in `ROSTER`: a persona, a `VoiceSpec` and a `Look`
(skin, hair colour and style, shirt, jacket, tie, glasses...). With only a voice *description*,
Qwen3-TTS VoiceDesign creates a brand-new synthetic voice the first time the character is
used, then clones it for every line so they always sound the same. To use a real recording
instead, set `reference_wav` + `reference_text`. Only use recordings you have the right to use,
such as your own voice or a voice actor who agreed to it.

## How it works

```text
topic ─▶ research ─▶ outline ─▶ write ─▶ rules ⟲ revise ─▶ critique ⟲ edit ─▶ scene plan ─▶ cards ─▶ (unload LLM) ─▶ voice ─▶ animate ─▶ render ─▶ reel + QA report
```

The GPU has 6 GB, so models take turns: the LLM writes and is unloaded, the diffusion model
paints and is unloaded, the voice models load last.

1. **Write: the writers' room** (`core/writers_room`, a fixed LangGraph workflow, the default). A
   Researcher searches the web and distils the results into a fact sheet, each fact naming its
   source (or logged as unsourced). An Outliner turns the sheet into a chain of beats, each a
   question that follows from the answer before and the answer that teaches one fact; a reviewer
   checks the outline against the sheet once. The Writer (`qwen3:14b`) writes speaker- and
   emotion-tagged lines from the outline, with a visual at every beat; the hard rules
   (`core/script_review.py`) send the whole script back up to 3 times. Then a Critic checks the
   facts against the sheet, whether each line follows from the last, and whether each line is in
   character and funny; an Editor rewrites only the noted lines, kept unless the Critic then finds
   more that must be fixed. The state is saved after every step, so an interrupted run continues.
   It was kept over the classic writer below by ablation A1 ([docs/ABLATIONS.md](docs/ABLATIONS.md)).
   A smaller version with three roles (`core/writers_room/small_room.py`, `SCRIPT_WRITER=small_room`: Planner, Writer,
   Fact checker) builds the plan on one running joke; ablation A6 will compare the two.
2. **The classic writer** (`core/dialogue_writer.py`, `SCRIPT_WRITER=classic`; lost ablation A1, to be removed).
   **Review & revise** (`core/script_review.py`, `core/fact_check.py`): deterministic checks for
   length, visual pacing, invalid code, missing highlight lines and monotone delivery, then an
   independent fact check (Qwen3 in thinking mode; asker lines are marked so deliberate wrong
   guesses are not flagged). Problems go back to the LLM as editor's notes; the best version wins.
   What whole-script revisions keep missing is then fixed in place, touching nothing else:
   code still too big for a phone is dropped, a card that stays up for more than 3 lines gets a
   new VISUAL for that stretch, and each fact-check finding gets its corrected line or card
   (`core/targeted_fixes.py`). Then a comedy pass (`core/comedy_review.py`): a "head writer"
   names the flat or out-of-character lines (a character using another's catchphrase must be
   fixed) and gives funnier replacements, swapped in one at a time and kept only if the
   structure and the facts still hold.
   **Scene plan** (`core/scene_plan.py`): every line becomes a directed beat: the speaker's
   expression and gesture, the listener's reaction, framing (two-shot or punch-in), a sound
   effect, the card that appears, the key terms the captions colour, and an estimated length.
   The animator, captions and renderer all follow it; it is saved as `<topic>_scenes.json`.
3. **Cards** (`services/visual_cards.py`, `services/image_generator.py`): flows and stacks are
   drawn from their steps (correct by construction), code becomes an editor window whose
   highlighted lines walk through it, takeaways become keypoint cards. Pictures are painted by
   SDXL-Turbo from a description in a shared house style (four candidates; CLIP keeps the closest
   one). `IMAGE_SOURCE=search` uses ranked web image search instead.
4. **Voice** (`services/voice_prep.py`, `services/voice_design.py`, `services/qwen_tts_generator.py`): each
   line is cloned from the character's best recording clip; a take must be heard by Whisper and match the
   recordings' voice (ECAPA, CPU). After 4 takes the next clip is tried, then the designed voice (made once from
   the character's description, best of 4 takes by Whisper). Lines are voiced in batches, denoised and checked by Whisper (all words? natural
   pace? nothing loud in the pauses?); failing lines are retaken, up to 4 times (once, if pace
   is the only fault: retakes rarely change it). Then pauses are softened, rushed lines slowed
   and loudness matched.
5. **Animate** (`services/character_rig.py`, `services/character_animator.py`): both characters
   are on stage for the whole reel. The rig draws body, head and arms as separate layers, so the
   head moves on its own. The speaker steps forward with a little bounce (a bigger punch-in on
   shocked or excited lines) and lip-syncs: mouth openness follows the voice's loudness frame by
   frame, and the letters choose the shape (closed m/b/p, round o/u, wide a, "ee" smile, f/v
   teeth). The speaker nods into loud syllables, raises their brows on the loudest, tilts the head
   with the emotion, alternates between looking at the camera and at their partner, gestures (jazz
   hands, shrug, pointing, crossed arms) and shakes on shocked lines. The listener watches the
   speaker and reacts (rolls their eyes at hype, worries at anger, nods along), and both breathe
   and blink. Rendered to one transparent video layer.
6. **Render** (`services/dialogue_video.py`): one FFmpeg pass: gameplay, cards swiping in (whoosh),
   title header, the character layer, karaoke captions in the speaker's colour, a pop on each turn,
   a deep boom under shocked lines, music ducked under speech, loudness normalised to -14 LUFS.

Visual types the LLM can use:

| type | on screen |
|---|---|
| `image` | a painted illustration (or a searched picture) in a card with a caption bar |
| `code` | syntax-highlighted editor window |
| `highlight` | the last code again, with the lines being discussed lit up |
| `keypoint` | big takeaway headline + bullets |
| `flow` | process diagram drawn from its steps — correct by construction |
| `layers` | hierarchy / stack drawn from its levels — correct by construction |

## Project layout

```text
main.py                     CLI (+ generate_video for Python)
config/
  characters.py             the cast: persona, voice, look, colour
  avatars.py                characters shown as a picture: where the mouth and eyes are
  settings.py               local model settings (.env overrides)
  reel_style.py             look & feel: layouts, caption styles, colours, volumes
  ollama/qwen3.Modelfile    chat template for importing a Qwen3 GGUF into Ollama
core/
  dialogue_pipeline.py      orchestrates write → plan → cards → voice → animate → render; generate_video()
  writers_room/             room.py: Researcher, Outliner, Writer, Critic/Editor as a LangGraph workflow (the default);
                            small_room.py: Planner, Writer, Fact checker
  dialogue_writer.py        the classic writer: draft/review/revise loop, fact check, punch-up
  writer_prompt.py          the writer's brief and tag format, shared by both writers
  script_finishing.py       last touches every script gets: code trimmed, card gaps filled, opening card
  script_model.py           DialogueScript data model (JSON + markup round-trip)
  script_parser.py          LLM output → DialogueScript (TTS-safe text cleaning)
  script_review.py          quality checks that drive revisions
  fact_check.py             independent technical review
  targeted_fixes.py         corrects only the lines and cards a reviewer flagged
  comedy_review.py          head-writer punch-up notes (funnier, more in character)
  cast_picker.py            choosing the characters: from --cast or from the menu
  scene_plan.py             each line as a directed beat: gesture, reaction, framing, sound, emphasis
  reel_report.py            QA report + stage timer
services/
  voice_design.py           creates each character's voice from its description
  qwen_tts_generator.py     voice cloning with per-take QA
  audio_cleanup.py          denoise, pause gating, pace, loudness, artifact metric
  word_aligner.py           Whisper word timings aligned to the script
  dialogue_audio.py         timing data + silent preview track
  character_rig.py          draws a character in any pose (emotion, mouth, blink, gesture, head, gaze) as a sticker
  avatars.py                animates a picture: lip-sync, jaw, blinking, head movement
  avatar_mouth.py           draws a picture's mouth as open and as wide as the lips are held
  character_animator.py     animates the cast over the reel into one alpha video layer
  lipsync.py                voice loudness + word letters -> mouth-shape timeline
  image_generator.py        SDXL-Turbo pictures (local)
  visual_cards.py           PNG cards (image, code, keypoint, flow, layers, title)
  image_fetcher.py          optional web image search + caching
  image_ranking.py          picks the most relevant, usable search result
  image_judge.py            LLM check that a search result shows the card's concept
  image_vision.py           CLIP: is it a figure? which candidate matches the prompt?
  line_cache.py             reuse voiced lines that did not change
  subtitles.py              word-timed captions in each caption style (ASS)
  sound_fx.py               generated whoosh, pop and boom; music lookup
  music.py                  composes the background beat (chords, bass, drums) when no track is supplied
  dialogue_video.py         FFmpeg graph builder + renderer
providers/llm/
  factory.py                chat_model() on Ollama or Groq; structured() for review verdicts; release_llm() frees the GPU
  retry.py                  waits out rate limits
scripts/                    check.py (lint + tests), benchmark.py (measures the checks), evaluate.py (many-topic QA),
                            verify_reel.py (size, fps, loudness, voice QA of a reel), download_models.py
tests/                      unit + integration tests
docs/DECISIONS.md           every design and model decision, with the evidence for it
```

## Tests

```bash
python scripts/check.py        # lint + all tests; run before every commit
```

End-to-end quality over many topics (renders each, summarises the QA reports into
`outputs/evaluation.json`, exits non-zero if any reel fails or has an unshippable line):

```bash
python scripts/evaluate.py "How DNS works" "Binary search" "How a mutex works"
python scripts/evaluate.py --file topics.txt --preview   # fast visual-only pass
python scripts/evaluate.py --file docs/eval_topics.txt --dry-run --out docs/eval_results.json   # scripts only: the writing loop
python scripts/verify_reel.py outputs/how_dns_works.mp4   # size, fps, loudness (ebur128), every line passed or a logged fallback
```

No GPU or network is needed for the tests (one renders a 5 s preview reel with FFmpeg). The LLM,
TTS and image models are exercised end to end by a real run; check the `.report.json`.

## Why these settings

Settings are chosen by ablation: one thing changes, everything else stays the same, and the difference is measured on
the same topics, twice each, with blind ratings by the owner. The method, the planned studies and every result are in
[docs/ABLATIONS.md](docs/ABLATIONS.md).

| Setting | Chosen | Why |
|---|---|---|
| `SCRIPT_WRITER` | `writers_room` | A1: scripts make more sense (3.5 against 2.67 out of 5, 12 scripts each); a narrow lead, and neither writer is funny yet (1.17 each) |

Still to run: five roles against three (A6), words per line (A2), the writer's and reviewers' temperatures (A3), a writer that thinks before answering
(A4) and the 8B model against the 14B (A5).

## Limitations

- **6 GB VRAM:** `qwen3:14b` runs partly on the CPU (~6 tokens/s), so a reel takes 20-35 min on
  a laptop RTX 3060, about half of it writing and reviewing the script.
  `OLLAMA_MODEL_NAME=qwen3:8b` is faster and fits on the GPU, with somewhat weaker jokes and facts.
- **Scripts still need a human read** before publishing: a 14B model sometimes leaves a garbled
  or overstated line that the reviews miss. The open issues from the latest test reels are listed
  in `docs/DECISIONS.md` (D24).
- **Pictures** are illustrations, not diagrams: image models cannot draw accurate labels, so
  structure is always shown with the drawn flow / layers / code cards.
- **Voice fallbacks:** a line no recording clip could voice uses the designed voice; a designed line whose takes keep failing
  is voiced in rescue mode (cloned from the speaker embedding) or shipped as its best take. All are listed in the QA report.
  On 2026-12-12 Dwight never reached his threshold (0.818, from only 5 windows of a 1-minute recording; his clones scored
  0.62-0.80), so his lines used the designed voice. A longer recording would give a sounder threshold.
- **Groq's free tier** limits tokens per minute: a run waits out the limits (9 waits, 150 s in all, in the 2026-12-12 run; the Groq client retries itself first), and
  a spent daily quota stops it with a clear error. Its verdicts need strict JSON-schema mode, which langchain-groq does not
  pass on, so `providers/llm/factory.py: structured` binds it itself.
- **15 GB RAM:** with the 14B model, SDXL-Turbo and the voice models taking turns, the machine runs close to its limit;
  closing other apps helps. A run from a saved script skips the LLM.
- **Not rerun on 2026-12-12:** the speech, facts and CLIP benchmarks and `evaluate.py --dry-run` over many topics. The
  local-model run of "How DNS works" wrote and fact-checked its script, then was stopped for low memory while loading
  SDXL-Turbo (see `docs/DECISIONS.md`, D48).
- **Characters** are 2D cartoon rigs (expressions, visemes, gestures, motion), not generated
  video. Local video-diffusion and talking-head models don't fit next to the TTS on 6 GB,
  and they can't keep a character consistent across a whole reel.
