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
  for whether it is funny and whether it makes sense from start to finish.
- **Recorded.** Each study gets an entry below: date, commit, model, setup, results table, conclusion. The raw numbers go
  in `docs/ablations/<study>.json`.

## Planned

| Study | Question | Settings compared |
|---|---|---|
| A1 | Does the writers' room write better scripts than the classic writer? | `SCRIPT_WRITER=classic` vs `writers_room` |
| A6 | Does the room need five roles? | `SCRIPT_WRITER=writers_room` vs `small_room` (Planner, Writer, Fact checker; D52) |
| A2 | How long should a line be? `WORDS_PER_LINE = 13` was never measured | `WORDS_PER_LINE` 13 / 10 / 16 |
| A3a | Is the writer's temperature 0.8 too high? | `SCRIPT_TEMPERATURE` 0.8 / 0.7 (Qwen3's advice without thinking) |
| A3b | Is the reviewers' 0.2 too low for thinking mode? | `REVIEW_TEMPERATURE` 0.2 / 0.6 (Qwen3's advice with thinking) |
| A4 | Should the writer think before answering instead of answering directly? | `WRITER_THINKING` false / true |
| A5 | Is the 14B model worth it, or does qwen3:8b (which fits the 6 GB GPU) write as well, faster? | every role on `qwen3:14b` vs every role on `qwen3:8b`, both with the 14B's sampling; local only |

Each is registered in `scripts/ablate.py` (`STUDIES`) and changes one setting in `config/settings.py`; the defaults
are today's values.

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

A1 ran first and kept the writers' room. A6 runs next, and A2-A5 on whichever room it keeps. Groq's free tier allowed only about five scripts a day
(2026-12-14), so a Groq screen of many settings takes days; A1 is settled by its local run, which covers both settings.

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
