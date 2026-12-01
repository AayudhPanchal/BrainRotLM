#!/usr/bin/env python3
"""
End-to-end quality evaluation over a list of topics.

    python scripts/evaluate.py "How DNS works" "Binary search" ...
    python scripts/evaluate.py --file topics.txt [--preview]

Each topic is rendered with a rotating cast; the QA reports are summarised
into outputs/evaluation.json and a table. Exits non-zero if any reel failed
to render or has a line below the shippable bar, so it can gate releases.
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

CASTS = [["michael", "dwight"], ["jim", "dwight"], ["michael", "jim"], ["creed", "dwight"], ["dwight"]]


def evaluate(topics, preview: bool):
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
        with open(os.path.join("outputs", "evaluation.json"), "w", encoding="utf-8") as f:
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

    rows = evaluate(topics, args.preview)
    print_table(rows)
    failed = [r for r in rows if not r.get("ok") or (not args.preview and r["min_heard"] < 0.5)]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
