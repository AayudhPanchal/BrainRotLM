# Decision log

Every significant choice made while building the Michael & Dwight reel pipeline, with the
evidence it rests on. New entries go at the end; "Current state" is kept up to date. Measurements
were taken on the machine described in D1 unless stated otherwise.

## Current state (2026-12-12)

- `python main.py --topic "How DNS works" --cast michael,dwight` makes a complete reel. With `LLM_PROVIDER=groq` it ran end
  to end on 2026-12-12 (`outputs/dns_groq_v2.mp4`: 1080x1920, 30 fps, -14.4 LUFS, 6 of 8 lines passed every voice check,
  2 logged fallbacks). The local-model run wrote and checked its script but was stopped for low memory (D48).
- Models: Qwen3-14B Q4_K_M via Ollama (writer; thinking mode for the fact check and comedy review) or Groq
  `openai/gpt-oss-120b`, both through LangChain (D47); Qwen3-TTS 1.7B VoiceDesign + Base; faster-whisper; SDXL-Turbo; CLIP.
- Voices: designed for every character (`public/media/voices/designed/`). The show recordings in `voices/originals/` stay
  unused (D45, D48).
- Everything is committed; `scratch/`, `outputs/` and media are ignored. Tests: `python scripts/check.py` (277 passing).
- Not rerun on 2026-12-12: the speech, facts and CLIP benchmarks, `evaluate.py --dry-run` over the topics in
  `docs/eval_topics.txt`, and the local-model DNS reel.

---

## D1. Hardware and model budget (2026-12-09)

**Machine (measured):** NVIDIA RTX 3060 Laptop GPU, **6 GB VRAM** (`nvidia-smi`), 15.2 GB RAM,
AMD Ryzen 7 6800HS (8 cores), 333 GB free disk, Python 3.11.9, torch 2.11.0+cu126 with CUDA
available, Ollama 0.20.5, FFmpeg 7.1 (bundled with `imageio-ffmpeg`).

**Decision:** models take turns on the GPU (LLM → unload → diffusion → unload → TTS), as the
pipeline already did. Nothing can share 6 GB: Qwen3-TTS alone used 5.8–5.9 GB while designing
voices (`nvidia-smi` during the run).

---

## D2. Characters: personalities from the show, voices and faces made from scratch

**Decision:** Michael and Dwight are added in `config/characters.py` as personas (the writing:
Dunder Mifflin, "False.", beets, "that's what she said"...), with **voices designed from a text
description** (Qwen3-TTS VoiceDesign) and **looks drawn by the rig** (navy suit + blue tie;
mustard short-sleeve shirt, glasses, centre parting). No actor's recording or face is used.

**Evidence / reasons:**
- The goal says "use only authorised voice references". `public/media/voices/` contains
  `michael.wav`, `dwight.wav` and `originals/` cut from the show (`misc/audio_cutter.py` reads
  `voices/originals/<voice>.wav`): recordings of the actors, which nobody here has the right to clone.
- The old committed reel (`outputs/how_dns_works.mp4`) used `public/media/avatars/michael.png`
  / `dwight.png`, caricatures of the actors' faces. The rig avoids reproducing a real person's likeness.
- **Collision found:** the voice path was `public/media/voices/<key>.wav`, so adding a `michael`
  key would have silently cloned the show clip. Designed voices now live in
  `public/media/voices/designed/` (`VOICE_DIR`); the show clips are left untouched and never read.

---

## D3. Script-writing LLM: Qwen3-14B (Q4_K_M), not the models already installed

**Decision:** `qwen3:14b` via Ollama, non-thinking mode. `.env` was changed from
`llama3.2:latest` to `qwen3:14b`.

**Evidence:**
- `.env` set `OLLAMA_MODEL_NAME='llama3.2:latest'` (3B), overriding the code default `qwen3:14b`.
- Installed alternatives tested. `qwen2.5-coder:14b` dry run (8 min 55 s) produced a generic,
  humourless script with no core idea: *"Exactly! It's a neural network, Michael. Think of it as a
  complex system that mimics how the human brain works."* No character voice, never mentions
  next-word prediction. Rejected: it is a code model.
- Qwen3-14B on the same topic: a hook ("ChatGPT is just a fancy autocomplete, right?"), Dwight's
  "False." correction, next-word prediction, attention with a highlighter analogy (see D12).
- Speed: ~6 tokens/s (32 tokens in 5.2 s) because 9 GB of weights only partly fit in 6 GB VRAM.
  A script with revisions takes ~15 min. Accepted: the goal ranks quality over speed. Qwen3-8B
  would fit fully on the GPU but is weaker at instruction-following and humour.

---

## D4. Downloads: IPv4-only fetcher, resumable, checksum-verified

**Decision:** model weights fetched with `curl -4 -C -` into the Hugging Face cache, then
verified against their SHA-256 (the blob name). `ollama pull` replaced by downloading the
official `Qwen/Qwen3-14B-GGUF` file and `ollama create` with Qwen3's chat template.

**Evidence:**
- `ollama pull qwen3:14b`: 0 of 9.28 GB after several minutes; Ollama log:
  `read tcp [2409:…]->[2606:4700:…]:443: wsarecv: An existing connection was forcibly closed`.
- Hugging Face CDN: `curl -6` → exit 6 (fails); `curl -4` → 206, 5 MB at ~330 KB/s. Python's
  downloader stalled for 30+ min with `Read timed out`.
- A first imported GGUF had template `{{ .Prompt }}` and capabilities `completion` only (no chat
  roles, no `think=false`). Recreated with the ChatML template → capabilities `completion, thinking`;
  a test call returned a clean answer with no reasoning text.

**Incident:** `Qwen3-TTS-VoiceDesign/model.safetensors` failed to load (`invalid JSON in header`).
Its first 1.35 GB were zeros: a pre-allocated `.incomplete` file left by an interrupted download
the night before, which curl resumed after. Fixed by re-fetching that byte range; both files
then matched their SHA-256 (`391e8db2…`, `836b7b35…`). The Base TTS model was also verified.

**Bug fixed in repo:** `scripts/download_models.py` used `*fp16.safetensors` for SDXL-Turbo,
which also matches the 6.94 GB single-file checkpoint that diffusers never loads. Now
`*/*fp16.safetensors` (only the diffusers folders).

---

## D5. Voices: Qwen3-TTS VoiceDesign once, then Base cloning per line

**Decision:** kept the existing Qwen3-TTS design (VoiceDesign creates a reference clip from a
description, best of 4 takes by Whisper; Base clones it for every line with per-take QA).
No other local TTS was downloadable in reasonable time over this connection (D4), and
Qwen3-TTS is the only installed model that can both design a new voice and clone it.

**Evidence (designed reference clips, librosa pyin):**

| voice | median f0 | IQR | pitch spread | Whisper |
|---|---|---|---|---|
| Michael | 196 Hz | 160–238 Hz | 5.6 semitones | 100% heard, 2.6 w/s |
| Dwight | 119 Hz | 100–140 Hz | 4.3 semitones | 100% heard, 2.6 w/s |

Distinct as designed: Michael a bright, animated tenor; Dwight a lower, flatter, clipped baritone.
Designing both took 26 min (once; cached afterwards).

---

## D6. Word-match QA: numbers spoken as words

**Decision:** the aligner merges Whisper's split thousands groups ("100" + ",000") and reads
"a hundred/thousand" as "one hundred/thousand".

**Evidence:** first full reel: line 6 flagged "only 80% of words heard" and retaken. Transcribing
the take gave *"About 100 ,000. Then it picks one, adds it, and does it all again."*: every word
was there. After the fix the same input scores 1.0 (regression test
`test_a_hundred_thousand_split_by_whisper_counts_as_heard`).

---

## D7. Lip-sync: shorter lip closures, lower open threshold

**Decision:** m/b/p closures get 0.35 of a vowel's share of the word; the mouth opens above 16%
(was 22%) of the line's loud level. Two new visemes: `smile` (e/i/y) and `teeth` (f/v).

**Evidence (mouth track of the 7-line test reel, 30 fps):** before, the mouth was closed 45–50%
of speaking frames (e.g. "map" spent ⅔ of the word with lips shut). After: closed 38% (includes
real pauses), wide 35%, small 10%, round 8%, smile 8%, teeth 2%; 6.1 shape changes/s, close to the
syllable rate of speech (~4–6/s).

---

## D8. Animation: head, gaze and brows move independently; sticker cut-out look

**Decision:** the rig draws body, head and arms as separate layers. The speaker nods into loud
syllables, raises their brows on the loudest, tilts the head by emotion, alternates gaze between
camera and partner, and punches in (+12% size) on shocked/excited lines. Listeners nod along or
tilt. Characters get a white 7 px cut-out border and a soft shadow.

**Evidence:** before, the whole sprite moved as one piece (sway, bob, scale), which looks
like a cut-out PNG sliding around. Contact sheets of the new poses show tilt, brows and gaze
changing while the body stays still (`test_head_motion_moves_only_the_head`). Over busy
Minecraft footage the characters blended into the background; the sticker border separates them.
Cost: ~0.3 s per new pose, cached.

---

## D9. Music: composed locally when none is supplied

**Decision:** `services/music.py` synthesises a 96 BPM lo-fi loop (chords, bass, drums), used
when `public/media/music/` is empty; ducked under speech as before.

**Evidence:** `public/media/music/` does not exist, so every reel so far had no music. Downloading
tracks raises licensing questions and needs the (slow) network; a composed loop has neither
problem. Check: librosa beat tracking measures 95.7 BPM; edges are silent so the loop is seamless.

---

## D10. Sound design: boom on shocked lines

**Decision:** a synthesised sub-bass "boom" lands under every shocked line (scene plan `sound`),
on top of the existing whoosh (cards) and pop (speaker change).

**Evidence:** the brainrot format punctuates reveals with a hit. The test checks its spectral
peak is below 150 Hz, so it is felt under speech without masking it.

---

## D11. Background slice: brightest and most colourful of 8 candidates

**Decision:** instead of a random start, sample 8 slices (3 frames each) and keep the one whose
darkest frame is brightest and most colourful.

**Evidence:** the first full reel landed on a night section of the Minecraft footage; the frames
were nearly black behind the cards. Picking costs ~4 s. Test: a video that is black for 30 s and
then colourful → a start of ≥ 30 s is always chosen.

---

## D12. Scene planning as its own stage

**Decision:** `core/scene_plan.py` turns each line into a beat (gesture, listener reaction,
framing, sound, visual, caption emphasis, estimated length), saved as `<topic>_scenes.json`.
The animator, captions and renderer read it.

**Evidence:** these choices were spread across the animator (gesture and reaction tables) and the
renderer (boom), so no single place decided how a line is performed, and nothing could be inspected.

---

## D13. Captions: key terms always coloured

**Decision:** words from the topic and on-screen cards (max 3 per line, longest first) stay in a
mint keyword colour in every caption style and pop bigger (132%) when spoken.

**Evidence:** on the test script it picks *chatgpt*, *next/word*, *token*, *score*: the words
that carry the idea. Uncapped, one line got 6 key terms, which would make nothing stand out.

---

## D14. Comedy pass: punch-up notes from a "head writer" persona

**Decision:** after structure and facts pass, a separate call names up to 4 flat or
out-of-character lines with replacements.

**Evidence (first Qwen3-14B run):** it correctly found the weak lines (e.g. Dwight saying
Michael's catchphrase "That's what she said."), but the full-script rewrite it triggered
broke the structure and was discarded, so no punch-up landed. → see D15.

---

## D15. Targeted fixes instead of whole-script rewrites

**Decision:** (a) punch-ups replace only the named lines' text (`apply_punch_ups`); (b) a stretch
of more than 3 lines under one card gets one new VISUAL from a small "one VISUAL for these
lines" request (`_fill_visual_gaps`). Both are kept only if the structure is no worse and the
fact check passes on the changed script.

**Evidence (first Qwen3-14B run, "How does ChatGPT actually work?"):** three whole-script
revisions in a row (11:32, 11:35, 11:38) still left *"One VISUAL stays on screen for 4 lines"*;
the punch-up rewrite (3 min 40 s) *"would have broken the structure"* and was thrown away.
A targeted swap cannot change the line count, speakers or visuals, and saves a ~4 min call.
A replacement may grow to 2x the line (min 14, max 30 words): the first limit (1.6x) rejected a
reasonable 5 → 11-word punch-up in tests.

## D16. Writer guard-rails from the first Qwen3 script

**Decision:** (a) each character's signature lines are marked "ONLY <name> ever says them";
(b) a new review rule: a speaker with 4+ lines may not play more than half of them with one emotion.

**Evidence:** in the same script Dwight closed with *"That's what she said."* (Michael's
catchphrase), and Dwight played 4 of his 6 lines "annoyed". The old rule (no emotion 3 times in
a row) never fired because his lines alternate with Michael's. One emotion means one face, one
gesture and one sampling tier for the voice, so it looked and sounded flat.

## D17. Fact checker: thinking mode, asker lines marked, pictures out, "it's fine" rows dropped

**Decision:** the fact check uses Qwen3 with thinking enabled (`chat_model(thinking=True)`, 8192
reply tokens); asker lines are labelled `(ASKER)`; painted pictures are checked by caption only;
rows whose verdict says the item is correct / a joke / "could be more precise" are discarded.

**Evidence (first full reel, 12:09):** 12 "problems", of which none was a real error. Four were
Michael's deliberate wrong guesses that Dwight corrects (lines 1, 3, 7, 11), four called the
analogy pictures "metaphors", one flagged the joke, and three said outright *"This is correct and
not misleading"*. The writer then attempted a full fact-fix rewrite (3 min 23 s), which was
rejected, so the script's real weaknesses were never addressed either.

## D18. First full reel: what was measured, and what changed because of it

`generate_video("How does ChatGPT actually work?", ["michael", "dwight"], 45)` →
`outputs/how_does_chatgpt_actually_work.mp4`, built in 35 min (script 19, pictures 4, voices 8,
animation + render 8). 1080x1920, 30 fps, H.264 + AAC 44.1 kHz, **-14.2 LUFS**, LRA 2.3 LU,
51.6 s, 12 lines, 99% of words heard by Whisper.

| problem seen | evidence | change |
|---|---|---|
| visual gap filler failed | the model answered `<VISUAL type="layers">A · B · C</VISUAL>`; " · " was not a step separator, so the card had 1 step and was rejected | flow/layers steps may also be separated by `·`, `•`, `\|`, `;` |
| reel 15% over target | 139 words → 51.6 s (2.7 words/s incl. pauses); the cap was 9 lines x 16 = 144 words | word budget = duration x 2.7 (45 s → 122 words, min 75%) |
| picture prompts cut mid-phrase | "A massive glowing brain composed entirely of" (7-word cap meant for 3-5-word search queries) | cap raised to 24 words |
| SDXL slow to load (≈2 min) | the 9 GB LLM was still resident (10 min keep-alive) | the LLM is unloaded before painting |
| captions described pictures | "A giant keyboard with glowing suggestions" | review rule: a caption sharing ≥60% of its words with the picture description is flagged; prompt asks for the lesson |
| Dwight said "That's what she said." again | the prompt rule alone did not hold | D19 |
| vague mechanism ("learns patterns", "deep learning") | no mention of tokens, transformers or attention mechanics | prompt: name the real mechanism with expert terms, each explained plainly |

## D19. Borrowed catchphrases are checked, and fixed line by line

**Decision:** a deterministic review rule flags a line where a character says another
character's signature line (3+ words, so "False." stays usable by anyone). Those lines are sent
to the comedy editor as MUST FIX, and punch-ups are applied one at a time, each kept only if it
does not add a structural issue.

**Evidence:** in the first full reel the editor proposed 4 punch-ups (including line 8, the
borrowed catchphrase), but they were tested as one batch; one longer Michael line pushed the
asker's word share over 42%, so all four were discarded, including the fix.

## D20. Pace-only retakes capped at two takes

**Decision:** a line whose only fault is pace gets one retake, then its best take is kept
(the clean-up slows rushed lines by up to 22%). Missing words and junk sounds still get every retake.

**Evidence:** lines 5, 8 and 11 (excited/shocked, "lively" sampling) took 4 takes each at
5.2–7.1 words/s and never passed: about 4 minutes of GPU time for no improvement.

## D21. Fact findings are fixed line by line (`core/targeted_fixes.py`)

**Decision:** each flagged LINE gets one request for a corrected line in the speaker's voice
(≤ 30 words); each flagged VISUAL one request for a corrected tag of the same type. Kept if the
structure is no worse and the fact check then finds fewer problems.

**Evidence (v2 reel, 12:54):** with D17 in place the fact check found exactly one real error:
Dwight answers Michael's "giant lookup table of all possible sentences?" with "Exactly." The
whole-script fix (3 min 17 s) "would have broken the structure" and was rejected, so the
wrong claim shipped in v2. The same pattern as D15: targeted edits cannot disturb the rest.

## D22. v2 reel evaluation

`outputs/how_does_chatgpt_actually_work.mp4` (v1 kept as `..._v1.mp4`): 37.7 s, 9 lines,
100% of words heard, -14.3 LUFS, built in 31.5 min.

Better than v1: the picture caption teaches ("Guess the next word"); real mechanism on screen
(flow "User inputs text → Model calculates probabilities → Picks most likely next word"; layers
Transformer / Attention / Tokens; keypoint); the catchphrase rule caught Dwight's borrowed line in
the draft; the ending is a callback ("I knew it all along").

Defects → changes:

| defect | evidence | change |
|---|---|---|
| layers card text collided ("Transformerhandles") and was cut ("smallest units of") | contact sheet frame 7 | rows with details are a near-full-width stack; the name column fits the longest name (font shrinks to fit), details wrap to two lines and shrink before being ellipsised |
| unreadable toy code card | `class LanguageModel` with a 90-character dict line; the "too big for a phone" issue survived 3 revisions | code still too big after the revisions is dropped with its highlights; the visual-gap fill gives those lines a new card |
| wrong "Exactly." shipped | fact finding not applied | D21 |

## D23. Reviewer input and reviewer model, from the v3 run

**Decisions:** (a) the fact checker sees code in a fenced block with its real line breaks;
(b) the comedy editor uses the same thinking model as the fact checker.

**Evidence (v3, 13:32):** the only fact finding was *"The pipe operator (|) is not valid Python
syntax"*. The pipes came from `_numbered` joining code lines with " | ", not from the code.
That false finding rejected all punch-ups. Separately, the non-thinking editor proposed garbled
replacements (*"No. That's what said. False."*).

## D24. v3 reel evaluation (`outputs/how_does_chatgpt_actually_work_v3.mp4`)

40.4 s, 11 lines, 99% of words heard, -14.2 LUFS, built in 20.5 min (the voice cache and the
2-take pace cap made voicing ~2 min instead of ~8).

Better than v2: the script names the real mechanism (transformer, attention as a spotlight,
"input text is tokenized → attention weights are calculated → next token is predicted"); the
revision loop reached 0 issues and 0 fact problems; Michael says his own catchphrase; picture
captions teach ("Predicting next token", "Attention mechanism").

**Still wrong in v3. These are the next fixes, not done yet:**
- Keypoint card: the model separated bullets with "·", so everything became one headline,
  cut off at "Uses attention to". The parser should split keypoint bullets on "·" / "•" like flow steps.
- Flow card steps are cut to one line ("Attention weights are"). Steps should wrap or shrink like the new layers card.
- Toy code (`model = Transformer()`) still appears on a non-coding topic; the prompt rule alone
  does not stop it. Candidate: drop code cards for topics where the reviewer says code adds nothing.
- Dwight's last line "No. That's what said. False." is garbled (from the writer's revision, not
  the punch-up) and "a memory of every book ever written" overstates what the model stores. A
  final "read-aloud sanity" check, or the thinking comedy pass (D23b, not yet run), should catch both.
- The reel is 40 s for a 45 s target; within budget (75-100%) but at the short end.

## D25. Setup workarounds made permanent

**Decision:** the one-off fixes from D4 now live in the repo instead of a temp folder:
`scripts/download_models.py` verifies every large file against its SHA-256 and has `--ipv4`
(IPv4-only resolution, plain HTTPS instead of Xet) and `--writer` (download the Qwen3-14B GGUF
and `ollama create qwen3:14b` with `config/ollama/qwen3.Modelfile`).

**Evidence:** a corrupted model file (1.35 GB of zeros) only showed up as a load error 20 min
into voice design; with verification it is reported at download time. `download_models.py --ipv4`
re-verified all five repos on this machine in 33 s with "checksums ok".

## D26. Default cast: Rex and Otto, original characters (2026-12-10)

**Reversed the same day:** the owner did not ask for this switch. The default cast is `michael`, `dwight` again.

**Decision:** the default cast is Rex (smoothie-truck hype-man; asks) and Otto (worn-out night-shift
data-centre technician; explains). They replace the sitcom duo as the default, because those are
well-known copyrighted characters. The old Rex and Otto were still close to that pair (a branch
manager and a rule-quoting colleague), so personas, voices, looks and catchphrases were rewritten.

**Evidence:** pose sheets of both characters in six poses: silhouettes differ at a glance (curly
orange hair and teal hoodie against a bald head, white mustache and purple cardigan).

## D27. Character drawing: smooth shapes, real hands, bigger on screen

**Decision:** smooth (Catmull-Rom) shoulders, hands with thumbs and knuckles, curly hair as one
outlined mop, new hoodie and cardigan outfits; speaker scale 0.98 -> 1.14, listener 0.80 -> 0.92.

**Evidence:** the preview contact sheet showed boxy shoulders, ball hands and about 500 px of empty
gameplay between captions and heads; the new stage check fills the 760 px layer without clipping.

## D28. The D24 list

| D24 problem | change | check |
|---|---|---|
| keypoint bullets on one row | one-row keypoints over 6 words split on `·` `•` `\|` | `KeypointRowTests` |
| flow steps cut to one line | steps shrink, then wrap to two lines | `FlowCardTests` and a rendered card |
| toy code on non-coding topics | the model is asked once whether the topic shows code; if not, code is banned and dropped | `CodeOnScreenTests` |
| garbled closing line | a final read-aloud check rewrites lines that do not make sense | `ReadAloudTests` |

## D29. v4 reel evaluation (`outputs/how_does_chatgpt_actually_work_v4.mp4`), first with Rex and Otto

49.2 s, 13 lines, 97% of words heard, -14.3 LUFS, LRA 2.5 LU, built in 43 min (script 30, pictures 1,
voices 4, render 7). Fact check: 0 problems.

| defect | evidence | change |
|---|---|---|
| one card on screen for 28 s | "Could not add a visual for lines 1-6"; the single request was not retried | up to 3 tries per card, two passes over long stretches; unusable replies are logged |
| flat jokes | "It's a neural network trained on 570 gigabytes of text - like if the internet had a caffeine addiction" | the brief now includes a short original example (microwaves) as a quality bar |
| read-aloud check made lines worse | its "problems" only quoted the lines back; "I'm on my break." became "I'm on shift break." | rows that quote the line back are ignored |
| four bare catchphrases as filler | lines 7, 8, 12 and 13 | review rule: at most one bare catchphrase |
| picture copied from the prompt | the robot librarian is the brief's own example | new example, marked "invent your own" |
| gibberish writing in a picture | "a spotlight shining on different parts of a sentence" | review rule: no written things in painted pictures |
| white bars beside pictures | square 768x768 picture in a wide card | pictures are now 896x576 |
| dark gameplay | near-black frames in the contact sheet | gamma 1.2, brightness +0.02 |

## D30. v5 reel evaluation (`outputs/how_does_chatgpt_actually_work_v5.mp4`)

42.8 s, 8 lines, 100% of words heard, -14.1 LUFS, peak -1.4 dBFS, built in 29 min. Better than v4:
the longest card is 12 s (was 28), pictures have no wide white bars, the gameplay is bright.

| defect | evidence | change |
|---|---|---|
| all 4 punch-ups rejected | e.g. "the first AI that only knows mangoes and bankruptcy!" "would break the structure" | asker share 42% -> 48%; punched-up scripts may run 15% over the word budget |
| vague explanations | "It's more like a complex system that learns patterns in language" | review rule for phrases that name no mechanism (explainer lines only) |
| layer card unreadable on a phone | text about 24 px high in the 1080 px frame | up to 4 rows: name (42 px) above detail (36 px) |
| arms frozen for a whole line | 10 frames over 1 s with the same arms | arms alternate between the planned gesture and a follow-up every 1.3 s |

## D31. Less memory for the script model (2026-12-10)

**Decision:** each revision sends only the latest draft back (not every earlier one), and the context
window drops from 16384 to 12288 tokens.

**Evidence:** Claude Code stopped the v6 run and the Ollama server because the machine (15.6 GB RAM) was
critically low on memory. Qwen3-14B keeps about 160 KB of state per context token (estimated from its
published shape: 40 layers x 8 heads x 128 x 2 x 2 bytes), so 4096 fewer tokens saves about 0.6 GB.
Not yet measured in a run.

## D32. Reference study

brainrot.mov (readable): scripts of about 45 s, hook-middle-CTA structure, karaoke and bold-pop captions,
two-speaker dialogue, 1080p. infosec_peter and ai__peter: login wall, no video readable, so their pacing,
editing and sound could not be compared. Our 45 s target, hook-first two-speaker scripts and caption
styles match what is stated; we end on a punchline instead of a call to action.

## D33. Cast on screen: speaker plates (`--presence plates`)

**Decision:** Claude does not draw, render or animate Michael, Dwight, Jim, Pam or Oscar as figures (they are
copyrighted characters) and does not clone the actors' voices. The cast is not replaced: the plates show each
character's name, colour, live voice waveform and reactions. The existing rig, looks, assets and the
`animated` default are unchanged.

**Consequence, unfinished against the goal:** expressions, gestures and lip-sync for the Office cast are not
provided by the plates. Jim, Pam and Oscar have no look, so a cast that includes them always gets plates.

**Evidence:** stills for 2, 3, 4 and 5 characters: no overlap, all inside the frame (`SpeakerPlateTests`).

## D34. Jim, Pam and Oscar; relationships; group scenes

**Decision:** three new characters (persona and designed voice), pair dynamics in `config/relationships.py` that go
into the writer's prompt, a review rule that everyone in a group of 3+ says at least two lines, and personal
listener reactions (`PERSONAL_REACTIONS`).

**Evidence:** in the first still of a five-person scene all four listeners "stare at camera". After the change the same
moment shows sighs / stares at camera / nods along / rolls eyes. The new voices are not designed yet.

## D35. Interrupted reels continue (`core/reel_job.py`)

**Decision:** the best draft and the finished script are saved per request under `temp_files/jobs/`; the same request
continues from there, and a finished reel clears them. `--start-fresh` ignores them.

**Evidence:** the v6 run of 04:52 was stopped while writing and left nothing to continue from; the script is the
longest stage (30 of 43 min in v4). Tested with saved, cleared and damaged files (`JobRecoveryTests`); not yet
with a real interrupted run.

## D36. Ollama started with a compressed context cache

**Decision:** `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` when starting the server. These are set for that
process only, not saved on the machine.

**Evidence:** the previous run was stopped for low memory (D31). The saving has not been measured yet.

## D37. v6 run: what its log and preview showed

The v6 run (Michael and Dwight) wrote its script (35 min) and was then stopped by Claude Code because the machine was
low on memory, just after the picture model loaded. There is no v6 video.

| problem | evidence | change | check |
|---|---|---|---|
| captions cut at an apostrophe | a picture caption came out as "It" | a tag attribute ends on the quote it opened with | `ScriptPolishTests` |
| all 4 punch-ups rejected | 2 "too long", 2 "would break the structure" | the comedy editor sees each line's word limit | tests; not yet a real run |
| a fact fix thrown away | 1 finding fixed, 2 new nitpicks elsewhere counted against it | only the corrected places count | `test_targeted_fixes` |
| card title ran past both edges | "HOW IT PREDICTS THE NEXT WORD" in the preview | titles shrink to fit | preview frames and a test |
| captions jumped to two rows | "USING PROBABILITIES BASED" | about 20 letters per row at size 80 | preview frames and a test |
| faint listener reactions | preview frames | larger, brighter text | preview frames |

## D38. Memory check before painting; outputs are never overwritten

**Decision:** pictures are skipped, with a warning, unless 9 GB of RAM is free; those cards become text cards. New reels and
scripts get a numbered name if the file exists. Scene plans still overwrite the previous one.

**Evidence:** 3.9 GB was free while the script model ran and about 8 GB after Ollama was shut down, so with the usual
programs open pictures will usually be skipped. The 9 GB threshold is an estimate from the model's weights (about 7 GB).

## D39. Diagrams light up step by step

**Decision:** flow and layers cards light up one step at a time (at least 1 s each), ending on the complete card; a card
that is on screen too briefly for that just shows everything.

**Evidence:** in the v6 preview five cards covered 51 s, so each sat unchanged for about 10 s. Checked in preview frames and
`SteppedDiagramTests`. Text-only cards still do not move.

## D40. v6 reel evaluation (`outputs/how_does_chatgpt_actually_work_v6.mp4`), first with speaker plates

41.9 s, 10 lines, 100% of words heard, 11 takes, -14.3 LUFS, LRA 2.5 LU, peak -1.4 dBFS. Built in 248 s from the saved
script (writing it took 35 min). Median pitch 233 Hz (Michael) and 127 Hz (Dwight); pauses between lines 0.12-0.35 s.
This was also the first real test of resuming: the script was not rewritten.

| defect | evidence | change |
|---|---|---|
| finished job's progress not cleared | skipping pictures changed `drawn_visuals_only`, which is part of the job's ID | a separate flag; regression test |
| glaring background | the picker favoured the brightest slice: white snow | scores exposure and penalises near-white; test |
| no painted pictures | 8.2 GB of RAM free, 9 GB needed | none: needs more free memory |
| two text cards static for 8-9 s | report: 0-9.1 s and 26.7-34.8 s | open; they replaced the two pictures |
| flat jokes | "No. You were right about the autocomplete part." | open; the punch-up fix (D37) has not been in a real run yet |
| pauses of 0.12 s | line start and end times in the report | open; check by ear |

## D41. New direction: the Stone Head and the Seagull (2026-12-10)

**Decision:** the owner picked an original pair: a deadpan moai and a frantic gull living on its head. The Office cast and
defaults stay saved. Figures are painted in an emoji style (`services/figures.py`), on their own stage
(`services/perched_stage.py`), with a hill-and-sea backdrop (`--theme island`) and a layout for tall characters
(`--layout tall`). A line with no words is a silent stare: cards clear, music stops, the camera pushes in.

**Evidence:** owner's feedback on the first test: "it is funny", but the moai should look like the emoji, the placement needed
thought, and the voice should be deeper. In the first test the statue's mouth was about 1800 px down the 1920 px frame, under
Instagram's caption; it is now at about 1510 px. The voice went from 92 Hz to 77 Hz (3 semitones, played slower like a tape). The gull's lines
measure 365 and 417 Hz.

## D42. Stone Head and Seagull: approved look and voice (2026-12-10)

**Decision:** gameplay fills the background while the two explain a topic (`--theme minecraft --layout tall`). The moai is
Google's Noto emoji (assets/emoji, licence kept there) with only its mouth animated. The gull is our own drawing in that style.
Cards use chat bubbles and icons. The moai's voice is played 1 semitone lower (`deepen_semitones=1`).

**Evidence:** owner's feedback: a hand-drawn moai was "very weird looking" and "should look EXACTLY like the meme"; with the emoji it
is "much better"; the hill-and-sea backdrop "completely missed" the gameplay format; at 3 semitones (64-78 Hz) the voice
was "too deep"; at 1 semitone (80-85 Hz) it is "fine now". Latest reel: `outputs/phone_listening_v2.mp4`, 49.1 s.
Three of its moai lines did not pass the automatic voice check (lines 2, 4 and 8).

## D43. Measured evidence for the project's claims; local by default, cloud optional (2026-12-11)

**Decision:** scripts are written by the local model unless `LLM_PROVIDER=groq` (needs `GROQ_API_KEY`).
`scripts/benchmark.py` measures the quality checks and writes `docs/benchmark.json`.

**Evidence:**
- Speech check: 384 of 400 deliberately damaged recordings rejected (99 words missing, 93 garbled, 92 cut short, 100 wrong
  line, out of 100 each); 0 of 100 undamaged lines rejected. Those 100 had passed the check once before, so 0 is a floor.
- Review loop: over 21 logged runs with at least one revision, 3.29 issues in the first draft against 1.05 in the best version;
  17 improved, 8 reached zero. The logs mix different models and versions of the rules.
- CLIP: accepted 43 of 43 cached figures, rejected 40 of 40 gameplay frames. An easy test: most figures had passed it before,
  and gameplay looks nothing like a diagram. It does not show that CLIP picks the right diagram.
- Fact check: 12 of 12 planted errors caught, no findings on the 12 correct versions (local Qwen3-14B, thinking). A small set
  with obvious errors, so subtle mistakes are untested. The cloud writer has not been run.

## D44. Choosing the characters; the Office cast drawn (2026-12-11)

**Decision:** without `--cast`, a menu asks who is in the reel (`core/cast_picker.py`); names or numbers. The menu
is `ROSTER` in `config/characters.py`, grouped by show, so a new character appears in it by being listed there. Scripts and
scheduled runs, where nobody can answer, still get Michael and Dwight.
Jim, Pam and Oscar now have a drawn look, and Creed is new. This replaces D33 for them: they are simple cartoons drawn by the
rig, with designed voices. The show recordings in `public/media/` are still not used.
A reel has at most two characters (`MAX_CAST`), at the owner's request; more is an error, also for saved scripts.

**Evidence:** owner: "keep only 2 conversing. do not want more than 2". In a test reel the four new voices were heard
100% by Whisper. All four are inside their pitch range.

## D45. Pictures for Michael, Dwight, Jim and Creed; the recordings stay unused (2026-12-11)

**Decision:** characters with a picture in `public/media/avatars/` are animated from it (`services/avatars.py`): the mouth is
painted out and redrawn for each lip-sync shape, the eyes blink, and the head tilts and nods. Arms and eyebrows do not move.
Pam's and Oscar's pictures were generated by the owner and cut out with `scripts/cut_out_avatar.py`.
The recordings in `public/media/voices/originals/` are not cloned; designed voices stay.

**Evidence:** owner: "use the avatar pictures". Owner also said the recordings are impressions by someone who agreed.
Transcribing all four showed, for Michael, Jim and Creed, 8-12 minutes of scenes with other characters answering, and for
Dwight a one-minute monologue from the show. That does not look like one person's impressions.

## D46. Smoother lip-sync and larger characters (2026-12-11)

**Decision:** picture characters no longer switch between six mouth shapes. The lips ease from one shape to the next
(`lipsync.blended`), open further on loud syllables, and start 50 ms before the sound; the jaw drops with them and the mouth is
drawn in the picture's colours (`services/avatar_mouth.py`). Characters are about 18-22% larger: speaker 1.14 -> 1.34,
listener 0.92 -> 1.12.

**Evidence:** owner: "the lip sync looks a little unnatural", "make the characters a little larger". In the Creed and Jim
reel the mouth was 1 frame late; now it is 0 frames off and follows the sound more closely (correlation 0.63 -> 0.69). In the
other two reels the colours of ties and scenery are too close to the mouth's for this measurement to be trusted.

## D47. LangChain for both providers; review verdicts as structured output (2026-12-12)

**Decision:** the chat models are LangChain's `ChatOllama` (local, default) and `ChatGroq` (`LLM_PROVIDER=groq`), from
`providers/llm/factory.py`; the old hand-written wrappers went with the RAG code. The fact check and the comedy review no
longer scrape `LINE n: x -> y` rows from free text: they ask for a pydantic schema (`FactCheckVerdict`, `PunchUpAnswer`)
through `factory.structured`. On Ollama that is `with_structured_output(method="json_schema")`, which constrains decoding.
On Groq it is a strict `response_format` bound by hand, because langchain-groq drops `strict=True`. The GPU unload
(`release_llm`) and the rate-limit wait (`retry.invoke_with_retry`) are unchanged and wrap the structured calls too.

**Evidence:**
- Qwen3-14B in thinking mode with a schema: the answer parsed and the reasoning stayed separate (probe, 53 s); in the local
  DNS run both fact checks and the comedy review (4 punch-ups) parsed.
- Groq, tool-calling mode (langchain-groq's default): when nothing was wrong, gpt-oss replied "No findings." as text, the API
  returned 400 `tool_use_failed`, and the fact check was skipped. Non-strict JSON-schema mode: in a full run the comedy review
  got the schema itself back and was skipped. Strict mode: 6 of 6 probe calls parsed (3 comedy reviews, 3 empty fact
  checks), and the full Groq run (`outputs/dns_groq_v2.mp4`) had no skipped review.
- Tests without network: `tests/test_llm_providers.py` builds the real `ChatGroq` with a mocked transport (routing, a 429
  waited out for the provider's 2.5 s + 1 s, the strict schema), `tests/fake_llm.py` scripts structured replies.

## D48. Voices cloned from the recordings by default (2026-12-12; supersedes D45)

**Decision:** `--voice-source original` is the default. Each character with a recording in
`public/media/voices/originals/` is cloned from it; `--voice-source designed` keeps the designed voices.

**Consent:** Reference recordings provided by consenting voice actors (friends of the author) for this project; raw audio
not distributed. `originals/` and `private_refs/` are gitignored, and `tests/test_repo_hygiene.py` fails if either is tracked.

**How it works:**
- `scripts/prepare_original_voices.py` (`services/voice_prep.py`): mono 24 kHz, demucs vocals, Whisper segments without
  music, laughter or unsure text, ECAPA keeps the main voice (other speakers and overlaps drop out), 3-12 s windows scored
  by SNR, Whisper confidence and similarity, best 5 kept with their transcripts as reference text. Threshold: the 5th
  percentile of each held-out window's similarity to the average of the others. Cached by the recording's hash; the
  pipeline prepares a missing manifest by itself.
- Cloning (`services/qwen_tts_generator.py`): a take is accepted only if Whisper hears the script and its ECAPA similarity
  reaches the threshold. 4 takes from clip 1, 4 from clip 2, then the designed voice. The QA report names every fallback;
  the voice cache key carries the source and the clips' hash. ECAPA runs on the CPU; the LLM is unloaded before TTS,
  Whisper, demucs and SDXL; memory is freed and free RAM checked (3 GB minimum) between stages.

**Evidence (2026-12-12):**
- Recordings: no music markers from Whisper in any file. Prepared:

  | character | recording | main voice kept | windows | threshold |
  |---|---|---|---|---|
  | michael | 8.33 min | 5.13 min | 36 | 0.639 |
  | creed | 12.21 min | 4.81 min | 39 | 0.591 |
  | jim | 10.04 min | 1.44 min | 8 | 0.630 |
  | dwight | 1.09 min | 0.72 min | 5 | 0.818 |

- "How DNS works", `michael,dwight`, default settings (`outputs/dns_original.mp4`; script by the local Qwen3-14B,
  resumed from the run that was stopped for low memory): 1080x1920, 30 fps, -14.4 LUFS, 62.3 s. Michael: 5 of 5 lines from
  his recording (clip 1; similarity 0.65-0.71 vs 0.639), 4 passing every check, 1 kept with a fast pace (4.2 words/s,
  logged). Dwight: 0 of 4; 8 takes each reached 0.62-0.80 against 0.818, so all 4 used the designed voice (logged).
- Dwight's threshold rests on 5 windows from one monologue: real segments of it agree with each other more than clones do.
  It was left as calibrated rather than lowered after the fact; more of his recording would give a sounder threshold.

## D49. The writers' room: Researcher, Outliner, Writer, Critic/Editor as a fixed LangGraph workflow (2026-12-14)

**Decision:** scripts are written by `core/writers_room` (`SCRIPT_WRITER=writers_room`, the new default): a web search
distilled into a fact sheet with sources, an outline of beats (question -> answer -> what is shown) checked once against
the sheet, the dialogue from the outline, whole-script revisions for the hard rules, then one Critic that checks facts
against the sheet, flow, character and humour, and an Editor that rewrites only the noted lines. It is a fixed LangGraph
`StateGraph`, not agents that choose their own tools: a 14B local model at ~6 tokens/s is slow and unreliable at choosing
tools, and ablations need every run to take the same steps. The state is a pydantic model saved to the job folder after
every step; an interrupted run starts at the first step whose result is missing. The classic writer stays as
`SCRIPT_WRITER=classic` until ablation A1 ([ABLATIONS.md](ABLATIONS.md)) compares the two; the prompt and the finishing
steps both writers share moved to `core/writer_prompt.py` and `core/script_finishing.py` (the prompt is byte-identical in
all 64 combinations of cast and rules, checked against the previous version).

**Why, from piece 3 of the pipeline review (2026-12-14):**
- The classic writer's punch-up and read-aloud passes threw away every improvement if the fact check found anything at
  all, including a finding left from before; the Editor's rewrites are kept unless the Critic then finds *more* that must
  be fixed.
- The fact check ran up to five times per script, each a thinking call; the room has one critique per edit round.
- Facts came only from the model's memory; the room's Critic checks against a sheet whose facts name their source.
- The pending script-coherence fix (a structured, checked chain of questions instead of "one fact per line") is the
  Outliner.

**Not used:** the SQLite checkpointer (`langgraph-checkpoint-sqlite`) would have upgraded `langgraph-checkpoint` and added
packages that could not be vouched for (`meteorjson`, `sqlite-vec`); LangGraph's in-memory checkpointer dropped the
`DialogueScript` dataclass from the state in a probe. Saving the pydantic state as JSON needs neither.

**Evidence, first real run** ("How DNS works", `michael,dwight`, Groq `openai/gpt-oss-120b`, `--dry-run`, 3 min):
- Every typed answer parsed in Groq's strict mode: fact sheet (7 facts), outline (5 beats), outline check (no problems),
  two critiques. Draft 2 rule issues -> revision 1 left 1 (the asker had 49% of the words, limit 48%); revision 2 changed
  nothing, so revising stopped. The Critic flagged one wrong fact (Dwight answered "False" to "a phone book for the
  internet", which the sheet supports); the Editor rewrote that line and the second critique found nothing.
- The conversation follows one chain of questions (cache -> resolver -> root/TLD/authoritative -> UDP port 53 -> root
  servers), but it reads as a polite Q&A: one joke, at the end, and the Critic raised no `flat` note. Whether the room is
  funny enough is for A1's blind ratings to settle.
- 4 of 7 facts were unsourced, among them "cached records can keep old IPs for up to 48 hours". The sourced ones pointed at
  DuckDuckGo redirect paths (`/go/v1/...`): ddgs's `auto` backend sometimes uses Brave, which returns those instead of
  addresses (probe: Bing gave cloudflare.com, freecodecamp.org, aws.amazon.com for the same query). Such results are now
  dropped (`research.pages`), so a fact is either backed by a page anyone can open or logged as unsourced.
- Tests: `tests/test_writers_room.py` (11, no network); 319 in all pass.

## D50. The writers' room stays the writer (2026-12-15)

**Decision:** `SCRIPT_WRITER=writers_room` stays the default, and the classic writer is to be removed.

**Evidence:** ablation A1 ([ABLATIONS.md](ABLATIONS.md)), 12 scripts per writer on `qwen3:14b`, rated blind by the owner:
makes sense 3.5 against 2.67, funny 1.17 against 1.17, 29 against 25 minutes per script. The lead is narrow: without the
binary search topic it is 3.2 against 3.0, and the room was worse at Dwight's monologues (2.75 against 3.75).

**Open:** neither writer is funny (21 of 24 scripts rated 1 out of 5).

## D51. Between Michael and Dwight, Michael asks and Dwight explains (2026-12-15)

**Decision:** `scripts/evaluate.py` no longer gives a topic to `dwight, michael`; every Michael and Dwight script has
Michael asking.

**Why:** the owner's remark after rating A1: Michael is the clueless one who asks, Dwight is the one who answers. The
default cast already had this order; only the evaluation's rotating cast swapped them, in 8 of A1's 24 scripts. Scripts
made from here on are therefore not directly comparable with A1's on those topics. An explicit `--cast dwight,michael`
still does what it says.

## D52. A small room with three roles, to be compared with the five-role room (2026-12-15)

**Decision:** `SCRIPT_WRITER=small_room` (`core/writers_room/small_room.py`) writes a script with a Planner (facts, the
asker's one misunderstanding and the beats, in one call), a Writer (a draft and at most one revision) and a Fact checker.
The five-role room stays the default until ablation A6 compares them.

**Why, from the logs of A1's 12 room scripts (`qwen3:14b`):**
- The outline check found no problem in 13 of 13 checks.
- The first revision cut the rule problems from 67 to 35 in total; only 3 of the 19 second and third revisions cut them
  further, at about 5 minutes per script.
- The Critic left no note on 10 scripts and one note on each of the other two. It never called a line flat, though the
  owner rated 11 of the 12 a 1 for funny. The common fact check found 7 problems in the scripts it had passed.
- All 12 scripts ended over the limit of 122 words (123 to 214).

**What is different besides the number of roles:**
- The joke is part of the plan. Every beat is a wrong guess that follows from one misunderstanding, and its correction
  teaches the fact. The five-role Outliner plans "no jokes", and its Writer follows that plan beat by beat.
- The word limit is split over the beats, and the Writer is told the limit of each line.
- The Fact checker judges facts only, and never the asker's lines, which are wrong on purpose.

**Changed for every writer:** "that's what she said" is out of Michael's persona and signature lines, and the hard rules
flag it from anyone (it was in 7 of A1's 24 scripts, all rated 1 for funny). A flagged line is now rewritten with the lines
before and after it in view. Because of both, A6 writes the five-role room's scripts again instead of reusing A1's.

**Evidence so far:** two scripts on Groq (`gpt-oss-120b`), 102 and 107 words, 1 rule problem left in each, 79 and 145 s
including rate-limit waits. The first lost the running joke after its first line; making the wrong guess a required
field of every beat fixed that in the second ("How DNS works": a delivery truck from the first line to the last).

**Tried out on `qwen3:14b`** (2026-12-15, five scripts on four topics that are not in the study, 11 to 14 min each):
- The first had no physical thing to misunderstand, 143 words, and 67% of them Michael's. Now the thing must be physical and
  everyday, both lines of a beat have a word limit, and the Planner sees a short example. The next four had 99 to 116 words.
- Dwight was bland while the plan's corrections were neutral, because the Writer copies them; the Planner now writes them
  with his attitude.
- A plan copied an exchange from the example (browser cookies) into "What is an API", and the Fact checker missed it. The
  example is now about the stock market, and a plan that copies a line of it is made again.
- Still seen in the last one: an invented statistic that the Fact checker missed ("90 percent of attacks"). The Planner is now
  told to use no number outside its sheet; this was not tried again before A6.

**Search, for both rooms:** ddgs's automatic choice sometimes returned only redirect paths, which left a script without
sources. Yahoo and then Yandex are now asked by name; all six study topics got 5 to 8 pages.

Not rated yet. Tests: `tests/test_small_room.py`.

## D53. The writers' room keeps its five roles (2026-12-27)

**Decision:** `SCRIPT_WRITER=writers_room` stays the default; the three-role `small_room` (D52) is not adopted.

**Evidence:** ablation A6 ([ABLATIONS.md](ABLATIONS.md)), 12 scripts per room on `qwen3:14b`, rated blind by the owner:
makes sense 4.0 against 2.5, ahead on all 6 topics; 8 of the small room's 12 scripts were rated 2 or lower, against 1 of
the five-role room's. The small room's asker makes a new wrong guess in every beat, and the guesses do not connect
(binary search: "I'll just ask two people", "Like karate?"); its explainer read out "Fact:" labels in 4 scripts.

**What it costs:** the five-role room takes 27 minutes per script against 14, and 11 of its 12 scripts are over the
122-word limit (up to 277). The small room left fewer rule problems (1.42 against 3.25).

**Then:** the small room and the classic writer were deleted (D55).

## D54. Scripts must be simple and in character, not funny (2026-12-27)

**Decision:** a script is judged on whether it is very simple to understand and whether each character talks the way
they do. Being funny is no longer a goal.

**Why:** the owner's words after rating A6: "dont need it to be funny, it just has to be very simple to understand and
follow the character's way of talking." Across A1 and A6 no writer was rated funny (A1: 21 of 24 scripts rated 1; A6:
means 1.42 and 1.0), and the small room, which built its plan around a joke, was the hardest to follow.

**Follows from it:** later studies rate "makes sense" and "sounds like the character" instead of "funny". The prompts
that ask for jokes (the five-role room's Critic among them) are to be reviewed against this goal.

## D55. One writer left, and no unit tests (2026-12-27)

**Decision:** the classic writer (`core/dialogue_writer.py`, with its comedy pass `core/comedy_review.py`) and the
three-role small room (`core/writers_room/small_room.py`, `planner.py`, `fact_checker.py`) are deleted. The writers'
room is the only writer, so the `SCRIPT_WRITER` setting is gone too, and so is the classic writer's `draft.json`
resume file. The whole `tests/` folder is deleted; `scripts/check.py` is now only the unused-import lint, and it
lints `scripts/` as well. The planted-error cases for `scripts/benchmark.py facts` moved to
`docs/benchmarks/fact_cases.json`.

**Why:** the owner's call after A6 (D53). Both writers lost their ablations (A1, A6). On the tests, the owner said "I dont
want tests at all" and chose deleting the suite over only not running it. The suite took about 3 minutes; the last full
run before this change passed (332 tests, before commit `6c02826`).

**What is lost:** nothing now checks the code automatically except the lint. `tests/test_repo_hygiene.py` used to fail
if the voice recordings (`public/`, `private_refs/`) were ever tracked; only `.gitignore` keeps them out now. Studies A1
and A6 are taken out of `scripts/ablate.py`, because their writers are gone; their results stay in
`docs/ablations/` and [ABLATIONS.md](ABLATIONS.md). Everything deleted is in git history (commit `6c02826`).

## D56. The writer can be shown how each character really talks, to be compared in A7 (2026-12-27)

**Decision:** `WRITER_EXAMPLE=recordings` replaces the writer's one example, an invented exchange about microwaves
between characters A and B, with about 150 words of what each cast member really says in their own recording
(`services/voice_samples.py`). The default stays `microwave` until ablation A7 compares them; with it the writer's
prompt is unchanged, character for character.

**Why:** D54 asks for scripts that are simple and sound like their characters. The writer learns each character's voice
only from a persona description and a few catchphrases, and its one example is about made-up characters and built on
jokes ("how each joke IS the explanation"). The owner pointed to a Reddit thread (r/PromptEngineering, "Best prompt setup
to make LLMs write natural YouTube scripts", read 2026-12-27). Its main advice, from 4 of 6 commenters: paste a real
sample of the voice, because "a rule list on its own never did much, but the pasted sample changed the tone right away."
Those are anecdotes with 1 to 4 upvotes each and nothing measured, so A7 measures it.

**How:** each recording is cleaned the way the voice clips are (`voice_prep.character_segments`: vocals only, other
speakers dropped) and transcribed once into `private_refs/<key>/lines.json`, which is gitignored like the recording.
The sample is whole sentences taken at even steps through the recording, so Dwight's 65 seconds are not one story.
The writer is told never to reuse the lines, and a new hard rule flags any line that repeats 6 or more words in a
row of its speaker's recording. A cast without transcribed recordings keeps the microwave example.

**Ratings change with it:** from A7 on, the blind ratings are `makes_sense` and `in_character` (does each line sound
like the one saying it?), not `funny`.

**Not changed:** the rest of the prompt still asks for jokes (its COMEDY section), and so does the Critic. A7 changes
the example only, so its result is about the example.

## D57. The script model is Qwen3.5 4B, and the reviewers answer without thinking (2026-12-28)

**Decision:** `OLLAMA_MODEL_NAME=qwen3.5:4b-q4_K_M` writes and reviews every script, and `REVIEW_THINKING=false`.
Qwen3 14B is no longer used.

**Why only models that fit the card:** the owner's call (2026-12-27): "I wanna use LLMs that can fit on my graphics
card" (6 GB). Qwen3 14B ran about 45% on the CPU and took 27 minutes a script in A6.

**Which fit, with room for a 12k-token context:** `qwen3.5:4b-q4_K_M` (3.3 GB) and `phi4-mini` (2.5 GB). Not
`qwen3:8b` (5.2 GB before the context) or `gemma4:e4b` (about 6.6 GB in Ollama). Llama 3.2 3B was left out: every
source ranked it below these two, and this project dropped it before as too weak (D3). Qwen3.5 needed Ollama 0.40
(0.20.5 refused it, "requires a newer version of Ollama"); Ollama was updated to 0.40.26.

**Thinking off for the reviewers:** with thinking on, both trial scripts failed with an empty answer ("Invalid json
output"), after 5 to 7 minutes in one call. A test of the same research request alone thought for 15,800 characters and
answered in 4,509 tokens (133 s, done_reason "stop"); the calls that failed ran long enough to pass the 8,192-token
reply limit at the measured 34 tokens/s, so the model ran out of room while still thinking. With thinking off, the same
two topics were written in 179 and 138 s, and every study script since has been written (0 failures in 36).

**Qwen3.5 4B against Phi-4-mini** (ablation A9, the simple framework of D58, the six study topics; Phi-4-mini's second
run was stopped once the first made the answer plain). Raw data: `docs/ablations/a9_small_models/local/`.

| | `qwen3.5:4b` | `phi4-mini` |
|---|---|---|
| words per script (limit 122) | 79 to 157 | 23 to 198 |
| scripts with broken lines | 0 of 12 | 4 of 6 |

Phi-4-mini's scripts were not usable: binary search was 3 lines and 23 words, the first line only "..."; HTTPS and
deadlock had "Dwight:" inside the spoken text and lines like "data transfer encrypted"; garbage collection was about
rubbish trucks and compost ("He feeds it to his beet plants. It's magic."). Qwen3.5's were whole scripts on the topic,
with the problems D58 describes.

## D58. A simpler writing framework, voiced from each character's recording (2026-12-28; supersedes D56's setting)

**Decision:** the room keeps its roles (Researcher, Outliner, Writer, Critic, Editor), with these changes:
- **The Writer's prompt** is about 1,100 words instead of about 2,000: no COMEDY section, no invented microwave example,
  one rule for pictures (painted or searched, never both). It asks for plain words, one idea per line, an opening
  question, one everyday comparison, one example followed step by step and a closing line that pays off the opening.
- **Each character's voice** comes from about 150 words of what they really say in their own recording, always
  (`services/voice_samples.py`; D56's `WRITER_EXAMPLE` setting is gone), with signature lines allowed once each.
- **The brief** fixes the shape: one asker line (at most 8 words) and one answer (at most 14) per beat, then one closing
  line: 2 x beats + 1 lines.
- **Three drafts**, and the one with the fewest rule problems goes on to the revisions.
- **No outline check:** in A1 it found nothing in 13 of 13 checks (D52), and on the 4B model it was the call that
  failed first.
- **The Critic** notes wrong facts, lines that do not follow, garbled lines, lines too hard for an ordinary viewer and
  lines out of character; it no longer notes "flat" lines or calls the reel a comedy.
- **Two new hard rules:** a signature line said in more than one line, and a line that repeats 6 or more words of its
  speaker's recording.
- **Dwight's persona** says he corrects people "once in a while" with "False."; it used to say he corrects with "False."
  and opens facts with "Question:" or "Fact:", which the 4B model did in about a third of his lines.

**Evidence:** ablation A8 ([ABLATIONS.md](ABLATIONS.md)), 12 scripts per version on `qwen3.5:4b`. Against the room as
it was: Dwight's lines opening "False", "Fact" or "Question" 36% to 11%; Michael's lines about Dwight's beets, bears or
Mose 4 to 0; rule problems in the first draft 5.17 to 2.83; unfixed factual problems 0.17 to 0.08; the same length
(124 against 125 words a script; 5 of 12 over the limit in both) and speed (3.2 against 3.3 minutes).

**How it got there:** the first simple version (no comedy, recorded lines) ran long (153 words, 8 of 12 over), because
it left the number of lines open; fixing the shape and toning down the persona brought it to 121 words and 15%
catchphrase openings; three drafts then removed the last strays into Dwight's world. Tried and dropped: capping each
line's length in the answer's format. Ollama does enforce it, but cuts the text off mid-word ("...a "); the number of
beats is enforced exactly.

**Why not a different framework:** the user asked for no more than the job needs. Each change above is a prompt, a
number or one rule; the roles and code paths are the ones A1 and A6 kept.

**Open:** the owner's blind ratings of A8 (24 scripts) are still to come; the counts above are not ratings.

## D59. A draft is judged by how far it is from done, not by its number of problems; the LLM is gone before memory is checked (2026-12-28)

**Decision:** choosing among the three drafts, and keeping or dropping a revision, compare "badness": the number of rule
problems plus one for every 10 words outside the word range (`room._badness`). `release_llm` waits until Ollama
reports the model unloaded (up to 30 s) before the next stage checks free memory.

**Evidence:** the first full reel on the new framework (`outputs/check_dns_qwen35.mp4`, 2026-12-28) kept a 7-line,
56-word draft with 3 problems over longer ones, and then dropped a 133-word revision with 5 problems for a 60-word
version with 2: the reel was 19.7 s long. With badness, three new topics (DNS, recursion, vaccines) came out at 117, 120
and 120 words (range 104-122). The same reel skipped its painted pictures: "it needs 3 GB of free RAM and only 0.3 GB is
free", checked right after the unload request; 14 s later 8.9 GB was free. With the wait, the next run painted them.

**Also seen in that reel, for the voice work next:** 4 of 7 lines fell back to the closest take (Dwight's takes 0.72 to
0.77 against his threshold of 0.79; one of Michael's 0.45 against 0.64), and loudness was -15.2 LUFS against -14.

## D60. Two-pass loudness, the whole title, and why the gameplay looks soft (2026-12-28)

**Loudness:** the finished reel is measured and corrected with FFmpeg's two-pass `loudnorm` (audio only, the video is
copied; `dialogue_video.normalise_loudness`). The one pass inside the mix left the last two reels at -15.6 and -15.2
LUFS against -14; the check reel corrected this way measured -14.0 (`scripts/verify_reel.py`), same 19.7 s and 30 fps.

**Title:** the header pill kept only the first wrapped line, so "Why Google Needs Phonebook" read "WHY GOOGLE NEEDS". It
now shrinks the font (48 down to 36) until the title fits one line, and uses two rows only past that.

**Gameplay sharpness (not fixed):** both background files (`public/media/videos/minecraft.mp4`, `surfers.mp4`) are
640x360, so the 9:16 crop is 202 px wide and is scaled up about 5 times; the denoise and sharpen filters cannot put the
detail back. The fix is higher-resolution footage from the owner (1080p or better); Claude does not download gameplay
videos it has no rights to.

## D61. Voices: sampling stays; a fallback take is never one with junk in its pauses (2026-12-28)

**Study:** the 12 lines of the hash-tables script (Michael and Dwight), 3 takes each, cloned from the owner's chosen
references at today's sampling (0.68 / 0.76 / 0.86) and at livelier sampling (0.80 / 0.90 / 1.00); 72 takes, each
measured with the pipeline's own checks plus the spread of its pitch (std of F0 in semitones, librosa's yin on the
loud frames). Takes for listening: `outputs/voice_ab_now_then_livelier.wav` (each line today, then livelier).

| | today | livelier |
|---|---|---|
| Michael: voice match (threshold 0.64) | 0.65, 13 of 18 above | 0.66, 13 of 18 above |
| Dwight: voice match (threshold 0.79) | 0.75, 3 of 18 above | 0.77, 5 of 18 above |
| words Whisper heard | 99% | 99% |
| takes with junk in the pauses (louder than -7 dB) | 8 of 36 | 6 of 36 |
| pitch spread, Michael (his reference: 3.81) | 3.48 | 3.33 |
| pitch spread, Dwight (his reference: 5.98) | 4.30 | 4.07 |

**Decision 1, sampling stays as the owner approved it:** livelier sampling added no measurable expression (the pitch
spread fell slightly) and barely moved the voice match. The clones are flatter than the recordings, Dwight most (4.2
against 6.0 semitones); what the clone copies comes from the reference, and the references are the owner's choice by
ear (D48).

**Decision 2, the fallback prefers a clean take:** when no take passes, the take kept used to be the one most like the
recordings among those Whisper understood, even with a junk sound in a pause. It is now heard first, then free of junk,
then most like the recordings. In this study 8 lines had no passing take; the old rule would have kept a take with junk
on 3 of them although a clean one existed.

**Not tried:** Chatterbox, the other expressive cloning model that fits the card: it pins torch 2.6 and transformers
5.2, while Qwen3-TTS here runs on torch 2.11 and transformers 4.57, so it needs a second Python environment, which is
more than this project should carry.

**Why Dwight fails the voice check so often:** his threshold, 0.79, is the 5th percentile of his own recording's
segments, all from one 65-second story told in one tone; Michael's 8-minute recording gives 0.64. A longer, more varied
recording of Dwight would give both a fairer check and more for the clone to copy.

## D62. The split layout is the default (2026-12-28)

**Decision:** `DEFAULT_LAYOUT = "split"`: a dark panel on top holds the title and the explainer card, the gameplay fills
the bottom half with the characters standing in it, and the captions sit just under the seam (y 1060, moved from 960,
where they straddled the seam's accent bar). `--layout classic` keeps gameplay behind the whole frame.

**Why:** the gameplay files are 640x360 (D60). Full frame, the 9:16 crop is 202 px wide and scaled up about 5 times;
in the split layout the 1080x960 crop is scaled up about 2.7 times, and in the preview frames the Minecraft blocks stay
distinct where the full-frame reel smears them (`outputs/demo_split_preview2.mp4` against
`outputs/demo_noise_cancelling.mp4`, same script). brainrot.mov's own API example uses `"layout": "split-screen"`
(<https://brainrot.mov/api-docs>, read 2026-12-28); the site publishes no picture of its layouts, so this is the
closest stated match, not a measured one.

**Still:** the panel leaves dark space under short cards; better footage remains the real fix for sharpness.

## D63. Voices: what else was tried, and kept as it was (2026-12-28)

**Best of three takes instead of the first that passes** (simulated on D61's 72 takes): the voice match of the kept takes
rose by under 0.01 (Michael 0.706 to 0.715, Dwight 0.771 to 0.774), with the same lines passing. Weighing the pitch
spread as well brought Dwight's closer to his recording (4.37 to 5.00 semitones, his recording 5.98) but lost two
passing lines (5 to 3 of 12). Not worth three times the takes: a line's takes are much alike, and what they copy comes
from the reference.

**Dwight cloned from his whole recording (65 s) instead of the owner's span (26 s)**, his 5 lines of the demo script, 3
takes each:

| | owner's span | whole recording |
|---|---|---|
| voice match (threshold 0.79) | 0.75, 3 of 15 above | 0.50, 0 of 15 |
| words Whisper heard | 99% | 7% |
| takes with junk in the pauses | 1 | 13 |

The model breaks down on a reference that long. The owner's span stays, and `REFERENCE_SECONDS` (30 s) keeps longer
references out.

**What is left for the voices:** a longer and more varied recording of Dwight, cut into references of under 30 s and
chosen by ear (D48).

## D64. Painted pictures show the script's own comparison, as a real scene (2026-12-28)

**Decision:** the Writer's rule for painted pictures asks for the comparison the script itself uses, drawn as one real
scene with everyday objects, animals or people (as a children's book would), with no names, no abstract shapes and no
writing.

**Evidence:** the demo reel's picture was "Two jagged lines crashing and turning flat", painted as abstract shards; the
old sample's was a phone book and an array, painted as pages of garbled pseudo-text. A first rewrite gave one example
scene ("a librarian handing a boy the right book"), and the 4B model copied it word for word into "Why is the sky blue",
so the rule carries no example. Without one, four test topics asked for: "Shining flashlight through milky water" (sky),
"Fridge door slightly open, warm air leaves, cool air stays inside" (fridge), Dwight in a howling wind with headphones
(noise cancelling), and one narrative that named Michael and Jan (credit score), hence "no names".

## D65. A fallback take must sound like the character before a clean one wins; the asker opens (2026-12-28; corrects D61)

**Decision:** when no take passes, the take kept is ranked: heard by Whisper, then within 0.10 of the character's voice
threshold (`NEAR_VOICE`), then free of junk in its pauses, then most like the recordings. A new hard rule flags a
dialogue whose first line is not the asker's.

**Why:** D61 put "clean pauses" straight after "heard", and the next reel (`outputs/demo_sky_blue.mp4`) kept Michael
takes at voice match 0.27, 0.37 and 0.50 against his threshold of 0.64: clean, but hardly his voice. On D61's 72 takes:

| fallback rule | lines without a passing take | kept with junk | kept far from the voice (more than 0.10 under) |
|---|---|---|---|
| before D61: most like the recordings | 8 | 5 | 0 |
| D61: clean first | 8 | 2 | 1 |
| D65: near the voice, then clean | 8 | 3 | 0 |

The same reel's script opened with Dwight answering a question nobody had asked ("You see, that's false, because
Rayleigh scattering does it all!").

## D66. A recorded voice that drifts gets voiceprint-only takes before falling back; words spelled normally (2026-12-28)

**Finding:** in the sky reel (`outputs/demo_sky_blue.mp4`) Michael's kept takes scored 0.24 to 0.50 against his
threshold of 0.64 on three lines, at every sampling level. Those takes were in another voice: their median pitch was
176 to 302 Hz against his recording's 146 Hz. The trigger is the line: "Wait, so the air is actually changing colors?
Like magic?" scored 0.21 / 0.53 / 0.32, while the same words as a statement ("So the air is actually changing colors,
like magic.") scored 0.74 / 0.69 / 0.67 at 136-147 Hz; "Oh Ray-lee? Is that a thing where colors change?" scored 0.04,
-0.10 and -0.06.

**Voiceprint-only cloning** (Qwen3-TTS's x-vector mode: the speaker embedding, without the reference's audio and text)
on the same lines, 3 takes each:

| line | in-context (today) | voiceprint only |
|---|---|---|
| Michael, "Wait, so the air ... Like magic?" | 0.16 / 0.33 / 0.47 | 0.72 / 0.61 / 0.55 |
| Michael, "Oh Ray-lee? ..." | 0.16 / 0.13 / 0.51 | 0.55 / 0.65 / 0.64 |
| Michael, a plain question (hash function) | 0.53 / 0.68 / 0.50 | 0.58 / 0.57 / 0.63 |
| Dwight, two plain lines | 0.64 to 0.72 | 0.60 to 0.69 |

**Decision:** in-context cloning stays first (as good or better on ordinary lines). When every in-context take of a
line is more than 0.10 under the voice threshold, the line gets 4 voiceprint-only takes before the closest take is
kept. Re-voicing the sky reel this way (`outputs/demo_sky_blue_v3.mp4`) raised Michael's three lines to 0.59, 0.75 and
0.56. One of them kept junk measured at -1 dB in a pause, because it was the only take in his voice; the pause gate that
finishes every line turns pauses down to -22 dB, so it ships at about -23 dB, below a breath.

**Also:** the Writer is told to spell every word the normal way ("Ray-lee" was a sounded-out spelling of Rayleigh).

**Still:** 8 of the reel's 10 lines are flagged as fallbacks, 5 of them Dwight's at 0.71 to 0.78 against his 0.79: his
threshold comes from a 65-second one-story recording (D61). The flag does not change the audio.

## D67. Dwight's owner-chosen span is the best his recording offers (2026-12-28)

**Test:** Dwight's 5 lines of the sky script, 3 takes each, cloned from the owner's span and from the two other
sentence-bounded windows of 18-28 s in his 65-second recording that do not overlap its start.

| reference | length | voice match (threshold 0.79) | pitch spread of the takes |
|---|---|---|---|
| owner's span (16.6-43.5 s) | 26 s | **0.71**, 0 of 15 above | **4.03** |
| 0-19 s | 19 s | 0.70, 0 of 15 | 3.24 |
| 9-27 s | 19 s | 0.62, 0 of 15 | 3.40 |

**Decision:** the owner's span stays; it clones him most closely and most expressively. With D63 (the whole recording
breaks the model) this exhausts what his recording can give: no span reaches his threshold on these lines. More of
his voice, in more moods, is what would raise both.

## D68. The owner keeps the current footage and Dwight's current voice, and will rate A8 (2026-12-28)

Asked after D60-D67 showed what each would change, the owner chose to:
- **keep the 640x360 gameplay footage** (the split layout of D62 scales it up 2.7x instead of 5x; sharper footage was
  the remaining fix);
- **keep Dwight's voice as it is**: his owner-chosen span is the best his 65-second recording gives (D63, D67), so his
  lines will keep being flagged as fallbacks at 0.70-0.78 against his 0.79 threshold, a flag that does not change the
  audio;
- **rate A8's 24 scripts blind** (`docs/ablations/a8_framework/local/ratings.csv`). The framework choice of D58 stands
  on its counts until then; the ratings will confirm or revise it.

## D69. No brainrot.mov output could be compared (2026-12-28)

brainrot.mov's homepage (read 2026-12-28) links three example videos on `cdn.brainrot.mov`
(`vids/explainer_video_example_compressed.mp4` and two motion-control demos). The host has no DNS record, from this
machine's resolver and from 8.8.8.8 ("Could not resolve host"), so none could be fetched. Its pages and API docs give
no picture or spec of its layout, captions or pacing beyond: about 45-second scripts, "bold-pop, karaoke, TikTok-blast"
caption styles, Minecraft / Subway Surfers / GTA backgrounds, and a "split-screen" layout in its API example
([COMPARISON.md](COMPARISON.md), D62). Every one of those is matched here: 35-40 s reels from a 45 s target, karaoke and
four other caption styles, Minecraft and Subway Surfers footage, split screen by default. How close the result looks or
sounds to theirs cannot be shown without one of their videos.

## D70. Explain first, then converse, then add the characters' tone (2026-12-28; replaces D58)

**Why:** the owner read A8's scripts and called them "absolute garbage" that "do not even make sense" (first five rated
for making sense: 2, 1, 2, 3, 2 out of 5). In them Dwight answers "False." to true statements and Michael reacts to numbers
nobody has said yet. One prompt asked a 4B model for facts, logic, two characters, emotions and card tags at once.

**Decision:** the topic is the only input, and each step does one job: research -> explain -> converse (dialogue, or
monologue for one speaker) -> tone -> cards. The temperature is 0.3 instead of 0.8 (the owner: a high one "will mess
up coherence and meaning"). What is taught is settled before anyone is in character.

**What was tried on the way** (`qwen3.5:4b`; read by Claude, not blind-rated):

| step | tried | result |
|---|---|---|
| explain | the model invents an everyday comparison | poor ones: an API as a cake recipe |
| explain | a real situation where the topic is at work | kept |
| explain | JSON fields | empty answers ("using a phone app", "slow loading"); free-text notes kept |
| check | the 4B model reviews the plain lines against the facts | 5 notes on 2 scripts, all nitpicks, and its fixes were worse; dropped |
| tone | one line per call, JSON, a list of rules | lines unchanged, or the rules repeated back |
| tone | the whole script at once, personas with quoted phrases | the phrases glued to the ends of lines |
| tone | examples as earlier chat turns | the model answers the line instead of rewording it |
| tone | a list of "Plain: ... / Michael: ..." examples on unrelated subjects | kept |
| feelings | free text | "curious", "worried", which the animator does not know; limited to the known list by a schema |

**The tone cannot break the explanation:** code keeps a reworded line only if it has at least half of the plain line's
longer words, all its numbers, its question, its "no" and its "if", and otherwise keeps the plain line.

**Personas** now say how a character talks, not what they own or whom they know: the old ones asked for Toby, the mug and
Threat Level Midnight in every idea, and the scripts had them.

**Known limits:** no step checks the finished script's facts, so a wrong detail can get through (one recursion script
"multiplies" the items of a bill). The last scripts ran 104 to 155 words against a target of 104 to 122 for 45 s, so a reel can be about 10 s over. Code cards are
no longer written; edited script files can still have them.

## D71. One worked example, and a tone step that cannot change the meaning (2026-12-30; refines D70)

**Why:** the owner read the D70 binary search script: "script doesn't make sense properly". The tone step had dropped the
words "binary search" and added "It fails."; the plain draft was chosen by its length only; and the explanation was too
general to follow (a "messy" list, then a method that needs a sorted one).

**Decision:**
- explain: seven short notes (example, problem, three steps, name, catch) that follow one small example with real values.
  The request shows finished notes on another topic. Code rejects anything but the seven short notes, and an example that
  looks for a number missing from its own list. Lists are asked for only when the topic is about searching or sorting.
- converse: the notes in a fixed order, with one finished conversation or monologue on another topic to imitate.
- tone: a reworded line must keep 70% of the longer words (was 50%), the topic's name, its negation, and "if", "but",
  "only", "first", "then", "unless", "without"; a statement gets no question mark; no sentence of its own is added.

**Evidence** (`qwen3.5:4b`, saved fact sheets, read by Claude, not blind-rated):

| tried | result |
|---|---|
| thinking on for explain | 200 to 265 s a topic, one of five empty, still a wrong direction in binary search; dropped |
| thinking off, finished example shown | 5 to 8 s a topic, mostly right on five topics; kept |
| the list rule for every topic | recursion became a one-by-one search; limited to search and sort topics |
| whole script | 45 to 88 s; 102 to 145 words in the last runs (target 104 to 122) |

**Known limits:** nothing checks the facts, so small slips remain: in one run the middle of 50, 60, 70 is called 50, and a load
balancer example opens with a low phone battery that has nothing to do with it. The
strict tone check keeps many plain lines, so the characters are milder than in D70.
