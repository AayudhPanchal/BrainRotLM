#!/usr/bin/env python3
"""
End-to-end quality evaluation over a list of topics.

    python scripts/evaluate.py "How DNS works" "Binary search" ...
    python scripts/evaluate.py --file topics.txt [--preview]
    python scripts/evaluate.py --file topics.txt --dry-run --out docs/eval_results.json
    python scripts/evaluate.py --file topics.txt --dry-run --out docs/eval_results.json --resume

Each topic is rendered with a rotating cast; the QA reports are summarised
into outputs/evaluation.json (or --out) and a table. Exits non-zero if any reel failed
to render or has a line below the shippable bar, so it can gate releases.

--dry-run writes the scripts only (no voices, no video) and measures the writing loop:
the issues in the first draft and after each revision (read from the writer's own log),
the structure issues and unresolved fact-check findings left in the final script.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# The first of a cast asks, the rest explain: Michael is always the one who asks Dwight (D51).
CASTS = [["michael", "dwight"], ["michael", "dwight"], ["dwight"]]


# Both writers log "Draft: 14 lines, 120 words, 7 visuals, 3 issue(s)", then one such row per revision.
WRITER_LOGGERS = ("core.dialogue_writer", "core.writers_room")
_STAGE = re.compile(r"^(Draft|Revision \d+): (\d+) lines, (\d+) words, (\d+) visuals, (\d+) issue\(s\)")


def is_unresolved_fact(warning: str) -> bool:
    """A factual problem the writer could not fix: the classic writer's "Fact check" findings,
    or the writers' room's unresolved wrong_fact notes."""
    return "Fact check" in warning or ("Unresolved" in warning and "wrong_fact" in warning)


class WriterLog(logging.Handler):
    """Collects the writer's stage rows and warnings while one script is written."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.stages, self.warnings = [], []

    def emit(self, record):
        message = record.getMessage()
        stage = _STAGE.match(message)
        if stage:
            self.stages.append(int(stage.group(5)))
        elif record.levelno >= logging.WARNING:
            self.warnings.append(message)


def evaluate_scripts(topics, written=None):
    """Write each topic's script and measure the draft-review-revise loop. No audio, no video.
    `written`: rows of an earlier run by topic; those topics are kept, not written again."""
    written = written or {}
    from config.settings import settings
    from core.dialogue_pipeline import DialogueReelPipeline
    from core.script_review import find_issues

    pipeline = DialogueReelPipeline(start_fresh=True)
    writer_logs = [logging.getLogger(name) for name in WRITER_LOGGERS]
    rows = []
    for i, topic in enumerate(topics):
        if topic in written:
            rows.append(written[topic])
            yield rows
            continue
        cast = CASTS[i % len(CASTS)]
        row = {"topic": topic, "cast": "+".join(cast), "llm": settings.llm_model, "writer": settings.SCRIPT_WRITER}
        captured = WriterLog()
        for writer_log in writer_logs:
            writer_log.addHandler(captured)
        started = time.time()
        try:
            script = pipeline.write_script(topic, cast)
            remaining = find_issues(script, pipeline.requirements_for(45, cast))
            row.update(ok=True, seconds=round(time.time() - started), lines=len(script.lines),
                       words=script.word_count, visuals=len(script.visuals),
                       issues_per_stage=captured.stages,
                       structure_issues_left=remaining,
                       facts_unresolved=[w for w in captured.warnings if is_unresolved_fact(w)],
                       warnings=captured.warnings,
                       script=[f"{line.speaker}: {line.text}" for line in script.lines])
        except Exception as e:
            logging.getLogger("evaluate").error(f"{topic}: {type(e).__name__}: {e}")
            row.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
        finally:
            for writer_log in writer_logs:
                writer_log.removeHandler(captured)
        rows.append(row)
        yield rows


def scripts_written(path):
    """The topics an earlier run of --dry-run wrote successfully, with their rows."""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {row["topic"]: row for row in json.load(f) if row.get("ok")}


def print_script_table(rows):
    print(f"\n{'topic':40s} {'cast':16s} {'ok':3s} {'lines':>5s} {'vis':>4s} {'secs':>5s}  issues per stage -> left")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['topic'][:40]:40s} {r['cast']:16s} NO   {r['error'][:80]}")
            continue
        print(f"{r['topic'][:40]:40s} {r['cast']:16s} yes {r['lines']:5d} {r['visuals']:4d} {r['seconds']:5d}  "
              f"{r['issues_per_stage']} -> {len(r['structure_issues_left'])} structure, "
              f"{len(r['facts_unresolved'])} fact")


def evaluate(topics, preview: bool, out: str):
    from core.dialogue_pipeline import DialogueReelPipeline, slugify

    pipeline = DialogueReelPipeline()
    rows = []
    for i, topic in enumerate(topics):
        cast = CASTS[i % len(CASTS)]
        started = time.time()
        row = {"topic": topic, "cast": "+".join(cast)}
        try:
            video = pipeline.generate_reel(topic=topic, cast=cast, preview=preview)
            with open(os.path.splitext(video)[0] + ".report.json", encoding="utf-8") as f:
                report = json.load(f)
            heard = [line["words_heard"] for line in report["lines"]]
            row.update(
                ok=True, video=video, seconds=round(time.time() - started),
                lines=len(heard), visuals=report["summary"]["visuals"],
                avg_heard=round(sum(heard) / len(heard), 3), min_heard=min(heard),
                takes=report["summary"]["total_takes"], warnings=report["warnings"],
            )
        except Exception as e:
            logging.getLogger("evaluate").error(f"{topic}: {type(e).__name__}: {e}")
            row.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
        rows.append(row)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
    return rows


def print_table(rows):
    print(f"\n{'topic':40s} {'cast':16s} {'ok':3s} {'lines':>5s} {'vis':>4s} {'heard':>6s} {'min':>5s} "
          f"{'takes':>5s} {'secs':>5s}  warnings")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['topic'][:40]:40s} {r['cast']:16s} NO   {r['error'][:80]}")
            continue
        print(f"{r['topic'][:40]:40s} {r['cast']:16s} yes {r['lines']:5d} {r['visuals']:4d} "
              f"{r['avg_heard']:6.1%} {r['min_heard']:5.0%} {r['takes']:5d} {r['seconds']:5d}  "
              f"{len(r['warnings'])}: {'; '.join(r['warnings'])[:90]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("topics", nargs="*")
    parser.add_argument("--file", help="text file with one topic per line")
    parser.add_argument("--preview", action="store_true", help="skip TTS (fast layout/visual check)")
    parser.add_argument("--dry-run", action="store_true", help="write the scripts only and measure the writing loop")
    parser.add_argument("--out", help="where to save the results (default: outputs/evaluation.json)")
    parser.add_argument("--resume", action="store_true",
                        help="with --dry-run: keep the scripts already written in --out, write only the rest")
    args = parser.parse_args()
    topics = list(args.topics)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            topics += [t.strip() for t in f if t.strip() and not t.startswith("#")]
    if not topics:
        parser.error("give topics or --file")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    for noisy in ("httpx", "httpcore", "faster_whisper", "urllib3", "primp", "ddgs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    out = args.out or os.path.join("outputs", "evaluation.json")
    if args.dry_run:
        rows = []
        written = scripts_written(out) if args.resume else None
        for rows in evaluate_scripts(topics, written):           # saved after every topic
            with open(out, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
        print_script_table(rows)
        return 1 if any(not r.get("ok") for r in rows) else 0

    rows = evaluate(topics, args.preview, out)
    print_table(rows)
    failed = [r for r in rows if not r.get("ok") or (not args.preview and r["min_heard"] < 0.5)]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
