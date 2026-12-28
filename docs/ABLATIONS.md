# Ablations

Each study changes one thing in the pipeline, keeps everything else the same, and measures the difference.
The README's "Why these settings" table is drawn from the conclusions here, and every conclusion that changes
the code also gets a decision in [DECISIONS.md](DECISIONS.md).

## How a study is run

- **Screen, then confirm.** Every setting runs on Groq (`openai/gpt-oss-120b`) first, because it is fast. The best
  one or two then run again locally on `qwen3:14b`, the default model, so the conclusion holds for what the pipeline
  actually uses.
- **Topics.** 6 topics from `docs/eval_topics.txt`, each written twice per setting, so the table shows how much one
  setting varies from run to run as well as how settings differ.
- **Measured automatically** (`scripts/evaluate.py --dry-run`): hard-rule issues in the first draft and in the final
  script, unresolved factual problems, revision and edit rounds used, minutes per script, words per line.
- **Rated by the owner, blind.** The scripts are shuffled and shown without the setting that wrote them; each is rated
  for whether it makes sense from start to finish, and from A7 on whether each line sounds like its character
  (up to A6, whether it was funny instead; D54).
- **Recorded.** Each study gets an entry below: date, commit, model, setup, results table, conclusion. The raw numbers go
  in `docs/ablations/<study>.json`.

## Planned

| Study | Question | Settings compared |
|---|---|---|
| A1 | Does the writers' room write better scripts than the classic writer? | `SCRIPT_WRITER=classic` vs `writers_room` |
| A6 | Does the room need five roles? | `SCRIPT_WRITER=writers_room` vs `small_room` (Planner, Writer, Fact checker; D52) |
| A8 | Does a simpler framework, voiced from each character's recording, write better scripts on a 4B model? | the room as it was vs the simpler one (D58) |
| A9 | Which model that fits the 6 GB card writes best? | `qwen3.5:4b` vs `phi4-mini` (D57) |
| A2 | How long should a line be? `WORDS_PER_LINE = 13` was never measured | `WORDS_PER_LINE` 13 / 10 / 16 |
| A3a | Is the writer's temperature 0.8 too high? | `SCRIPT_TEMPERATURE` 0.8 / 0.7 (Qwen3's advice without thinking) |
| A3b | Is the reviewers' 0.2 too low for thinking mode? | `REVIEW_TEMPERATURE` 0.2 / 0.6 (Qwen3's advice with thinking) |
| A4 | Should the writer think before answering instead of answering directly? | `WRITER_THINKING` false / true |

Each is registered in `scripts/ablate.py` (`STUDIES`) and changes one setting in `config/settings.py`; the defaults
are today's values. A1 and A6 are no longer registered: the writers they compared the room with were deleted (D55).

**Why A3 matters (Qwen3-14B model card, read 2026-12-15, <https://huggingface.co/Qwen/Qwen3-14B>):** for thinking
mode it recommends temperature 0.6, top_p 0.95, top_k 20, and "**DO NOT use greedy decoding**, as it can lead to
performance degradation and endless repetitions"; without thinking, temperature 0.7, top_p 0.8, top_k 20. The
reviewers think at 0.2, near greedy. In A1's local run a classic comedy review thought for 37 minutes and then
returned broken JSON (2026-12-14, 17:41-18:19), which is what the card warns of.

**Sampling besides the temperature** was never set by the code, so each model used its own Modelfile: `qwen3:14b`
(imported with `config/ollama/qwen3.Modelfile`) has top_p 0.8, top_k 20, repeat_penalty 1.05 in both modes;
`qwen3:8b` from Ollama's library has top_p 0.95, top_k 20, repeat_penalty 1. `OLLAMA_TOP_P`, `OLLAMA_TOP_K` and
`OLLAMA_REPEAT_PENALTY` now pin them; unset, each model keeps its own. A5 pins both models to the 14B's values, so
only the size differs.

A1 ran first and kept the writers' room; A6 kept its five roles; A9 chose `qwen3.5:4b` and A8 the simpler framework. A5 (14B against 8B) is dropped: only models that fit the card are used now (D57). A2-A4 run on what A8 and A9 kept. Groq's free tier allowed only about five scripts a day
(2026-12-14), so a Groq screen of many settings takes days; A1 is settled by its local run, which covers both settings.

**2026-12-28 (D70):** the writer all of these studies measured is replaced. A2-A4 are dropped, and A8's ratings stop at
the first five of 24 (makes sense 2, 1, 2, 3, 2): they were enough to reject both of its settings.

## Results

### A1. Classic writer vs writers' room (2026-12-14 to 2026-12-15)

**Setup:** `qwen3:14b` locally, 6 topics x 2 runs per writer, on commit `6d4adb4` plus the then uncommitted writers' room.
The owner rated all 24 scripts blind. Two numbers in brackets are the two runs. Raw data: `docs/ablations/a1_writer/local/`.

| | `classic` | `writers_room` |
|---|---|---|
| makes sense, owner's blind rating (1-5) | 2.67 | **3.5** |
| funny, owner's blind rating (1-5) | 1.17 | 1.17 |
| hard-rule issues in the first draft | 4.92 (5.67 / 4.17) | 4.92 (5.33 / 4.5) |
| hard-rule issues left in the final script | 2.75 (2.83 / 2.67) | 2.42 (2.67 / 2.17) |
| factual problems found by the common fact check | 0.83 (0.33 / 1.33) | 0.58 (0.33 / 0.83) |
| minutes per script | 24.75 (20.25 / 29.25) | 28.99 (32.25 / 25.72) |
| words per line | 16.18 (16.48 / 15.87) | 14.63 (13.28 / 15.98) |

"Makes sense" by topic, both runs of each writer:

| Topic | Cast (the first asks) | `classic` | `writers_room` |
|---|---|---|---|
| Binary search | michael, dwight | 1, 1 | 5, 5 |
| How HTTPS encryption works | michael, dwight | 2, 3 | 3, 5 |
| How hash tables work | dwight, michael | 3, 3 | 4, 2 |
| What is a deadlock | dwight, michael | 2, 2 | 4, 3 |
| The TCP three-way handshake | dwight | 4, 4 | 4, 3 |
| How garbage collection works | dwight | 4, 3 | 2, 2 |

**Conclusion:** keep the writers' room. Its conversations are easier to follow, most clearly with the default cast
(michael, dwight: 4.5 against 1.75).

**How sure:** not very. The room won 3 topics, lost 2 and tied 1, and binary search makes up most of the gap: without it
the means are 3.2 and 3.0. The room was worse when Dwight narrates alone (2.75 against 3.75).

**Neither writer is funny:** 21 of the 24 scripts were rated 1 out of 5 and the best got 3. A1 does not say why.

**Not covered:** the Groq half stopped at the free tier's daily quota (the classic writer's first run only), so it is not
used. 8 of the 24 scripts had Dwight asking and Michael explaining, which the owner does not want (D51).

### A6. Five-role room vs three-role small room (2026-12-16 to 2026-12-19)

**Setup:** `qwen3:14b` locally, 6 topics x 2 runs per room, on commit `6c02826`. Both rooms wrote their scripts again,
because the hard rules changed with D52. The owner rated all 24 scripts blind. Two numbers in brackets are the two runs.
Raw data: `docs/ablations/a6_small_room/local/`.

| | `writers_room` (five roles) | `small_room` (three roles) |
|---|---|---|
| makes sense, owner's blind rating (1-5) | **4.0** | 2.5 |
| funny, owner's blind rating (0-5) | 1.42 | 1.0 |
| hard-rule issues in the first draft | 5.67 (6.17 / 5.17) | 4 (4.5 / 3.5) |
| hard-rule issues left in the final script | 3.25 (2.83 / 3.67) | 1.42 (1.5 / 1.33) |
| factual problems found by the common fact check | 0.33 (0.5 / 0.17) | 0.25 (0.33 / 0.17) |
| whole-script revisions | 2.08 (2.17 / 2) | 1 (1 / 1) |
| minutes per script | 27.29 (26.18 / 28.4) | 13.75 (14.67 / 12.84) |
| words per line | 15.45 (15.71 / 15.2) | 11.19 (11.41 / 10.97) |
| words per script (limit 122) | 111 to 277, 1 of 12 within the limit | 86 to 124, 11 of 12 within it |

"Makes sense" by topic, run 1 then run 2:

| Topic | Cast | `writers_room` | `small_room` |
|---|---|---|---|
| Binary search | michael, dwight | 3, 2 | 1, 2 |
| How hash tables work | michael, dwight | 3, 5 | 2, 4 |
| The TCP three-way handshake | dwight | 5, 3 | 2, 3 |
| How HTTPS encryption works | michael, dwight | 5, 5 | 5, 2 |
| What is a deadlock | michael, dwight | 4, 5 | 2, 3 |
| How garbage collection works | dwight | 3, 5 | 2, 2 |

**Conclusion:** keep the five-role room. Its scripts are easier to follow on all six topics, and 8 of the small room's
12 were rated 2 or lower against 1 of the five-role room's.

**Why the small room is harder to follow:** its plan makes every beat a wrong guess from the asker, and the guesses do
not follow from each other or from the topic (S04, binary search: "I'll just ask two people", then "Like karate?").
The explainer's lines also read out the plan's labels in 4 of its 12 scripts ("No. It's logarithmic time. Fact: 30 steps
for a billion items."). The five-role room's plain questions and answers were easier to follow, even when they were long.

**How sure:** fairly. The lead holds on every topic, both with Michael asking and with Dwight alone, and is 1.5 points on
the mean.

**What the five-role room still gets wrong:** 11 of its 12 scripts are over the word limit, up to 277 words against 122,
and it takes twice as long (27 against 14 minutes).

**Funny is no longer a goal.** After rating, the owner said a script need not be funny: it has to be very simple to
understand and sound like its characters (D54). The funny column was rated 0 for 10 of the 24 scripts, so its scale is
not the 1-5 of A1. How well each room keeps the characters' way of talking was not rated.

### A8. The room as it was vs a simpler framework, on `qwen3.5:4b` (2026-12-27 to 2026-12-28)

**Setup:** `qwen3.5:4b-q4_K_M` locally, reviewers not thinking (D57), 6 topics x 2 runs per setting. "current" is the room
at commit `ef830b2`, written from a separate checkout; "simple" went through three versions, each 12 scripts (D58).
Measured on the final scripts with the same counts for all. Raw data: `docs/ablations/a8_framework/local/`.

| | current | simple 1 | simple 2 | simple 3 (kept) |
|---|---|---|---|---|
| words per script (limit 122) | 125 (91-187) | 153 (115-293) | 121 (79-159) | 124 (97-166) |
| scripts over 122 words or 13 lines | 5 | 8 | 5 | 5 |
| Dwight's lines opening "False", "Fact" or "Question" | 36% | 32% | 15% | **11%** |
| Michael's lines in Dwight's world (beets, bears, Mose...) | 4 | 0 | 3 | **0** |
| the asker's share of the words | 51% | 53% | 51% | 50% |
| minutes per script | 3.3 | 2.8 | 2.5 | 3.2 |

From `ablate.py`, current against simple 3:

| | current | simple 3 |
|---|---|---|
| hard-rule issues in the first draft | 5.17 | **2.83** |
| hard-rule issues left in the final script | 1.58 | 1.5 |
| factual problems the room could not fix | 0.17 | 0.08 |
| problems the common fact check found (a 4B judge, so noisy) | 3.5 | 2.75 |
| share of the fact sheet with no source | 0.18 | 0.07 |
| revisions | 2.92 | 2.58 |

**Conclusion:** keep simple 3. It holds the length as well as the room did and says the catchphrases a third as often,
Michael never strays into Dwight's world, and it starts from fewer rule problems.

**How sure:** of the counts, fairly; of how the scripts read, not yet. The owner's blind ratings (`rating_sheet.md`, 24
scripts, rated for making sense and sounding like the character) are still to come.

**What the 4B model still gets wrong**, in both: lines out of order (an answer before its question), "False." before
agreeing, the odd wrong detail, and monologues that read as Dwight talking to himself.

### A9. Qwen3.5 4B vs Phi-4-mini (2026-12-28)

Both fit the 6 GB card. Simple framework 2, 6 topics; Phi-4-mini's second run was stopped once its first made the
answer plain. Raw data: `docs/ablations/a9_small_models/local/`. Phi-4-mini wrote broken scripts on 4 of 6 topics
(binary search: 3 lines, 23 words, the first only "..."; "Dwight:" inside spoken lines; garbage collection about rubbish
trucks and compost). **Kept: `qwen3.5:4b`** (D57).

### A3. The writer's sampling: today's against Qwen3.5's model card (2026-12-28)

**Setup:** `qwen3.5:4b`, the framework of D58 with the badness rule of D59, 6 topics x 2 runs. "now": temperature 0.8
on Ollama's top_p 0.95 (the model's thinking-mode default). "card": the model card's non-thinking values, temperature
0.7, top_p 0.8, top_k 20. Raw data: `docs/ablations/a3_writer_temperature/local/`.

| | now | card |
|---|---|---|
| words per script (limit 122) | 117 (100-156) | 123 (107-163) |
| scripts over 122 words or 13 lines | **2** | 5 |
| Dwight's lines opening "False", "Fact" or "Question" | 20% | 18% |
| hard-rule issues in the first draft / left at the end | 3.83 / 1.92 | 3.33 / 1.67 |
| factual problems the room could not fix | 0.25 | 0.42 |
| problems the common fact check found | 3.25 | 3.42 |
| minutes per script | 3.11 | 3.08 |

**Conclusion:** keep "now". The card's values are no better on any count beyond noise and hold the length worse.
"now" here is also the first run of the study topics with the badness rule: 2 of 12 over the limit, against 5 of 12
before it (A8, simple 3).
