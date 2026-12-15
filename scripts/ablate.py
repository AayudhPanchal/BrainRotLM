#!/usr/bin/env python3
"""
Ablations: write the same topics under each setting of one study, then compare (docs/ABLATIONS.md).

    python scripts/ablate.py a1_writer --provider groq             # write every script, then summarise
    python scripts/ablate.py a1_writer --provider groq --summary   # summarise what is written so far
    python scripts/ablate.py a1_writer --provider groq --scores    # add the owner's blind ratings
    python scripts/ablate.py a1_writer --provider local --scores --markdown   # the table for docs/ABLATIONS.md

Each setting of a study is a set of .env overrides. Every run is one `scripts/evaluate.py --dry-run`
over the study topics in its own process, so a setting never leaks into the next.

Order: on Groq, runs alternate between settings (A1, B1, A2, B2), so rate-limit waits fall on all of
them alike. Locally there are no rate limits, so the settings that need no internet go first: the
machine can be offline while they run. A run that needs the internet (Groq, or the writers' room's
web search) waits until there is a connection, and a room script written without its search is
written again.

A script already written is never written again: an interrupted study continues where it stopped,
and a topic that failed is retried, after waiting as long as the provider asks if it hit a rate limit.

Files, in docs/ablations/<study>/<provider>/:
    <setting>_run<k>.json   evaluate.py's rows: issues per stage, issues left, scripts, warnings
    judged.json             one common fact check of every finished script's spoken lines, so both
                            settings are judged alike (each writer's own reviewer differs)
    summary.json            the table below, per setting
    rating_sheet.md         every script, shuffled within each topic, without the setting that wrote it
    ratings.csv             the owner fills in funny and makes_sense, 1 to 5
    blind_key.json          which setting wrote which script: not to be opened before rating
"""

import argparse
import csv
import json
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TOPICS_FILE = os.path.join("docs", "ablations", "topics.txt")
PROVIDERS = {"groq": {"LLM_PROVIDER": "groq"}, "local": {"LLM_PROVIDER": "ollama"}}

ROOMS = ("writers_room", "small_room")      # the writers that search the web for their facts
SAMPLING_OF_THE_14B = {"OLLAMA_TOP_P": "0.8", "OLLAMA_TOP_K": "20", "OLLAMA_REPEAT_PENALTY": "1.05"}

STUDIES: Dict[str, Dict[str, Dict[str, str]]] = {
    "a1_writer": {
        "classic": {"SCRIPT_WRITER": "classic"},
        "writers_room": {"SCRIPT_WRITER": "writers_room"},
    },
    # Does the room need five roles? The small room has three, and builds the plan on one running joke.
    "a6_small_room": {
        "writers_room": {"SCRIPT_WRITER": "writers_room"},
        "small_room": {"SCRIPT_WRITER": "small_room"},
    },
    # A2-A5 run on the writer A6 keeps (SCRIPT_WRITER in .env); the first setting of each is today's.
    "a2_words_per_line": {
        "13": {"WORDS_PER_LINE": "13"},
        "10": {"WORDS_PER_LINE": "10"},
        "16": {"WORDS_PER_LINE": "16"},
    },
    # Qwen3's model card: temperature 0.7 without thinking, 0.6 with it, and never greedy decoding in
    # thinking mode ("can lead to performance degradation and endless repetitions").
    "a3_writer_temperature": {
        "0.8": {"SCRIPT_TEMPERATURE": "0.8"},
        "0.7": {"SCRIPT_TEMPERATURE": "0.7"},
    },
    "a3_review_temperature": {
        "0.2": {"REVIEW_TEMPERATURE": "0.2"},
        "0.6": {"REVIEW_TEMPERATURE": "0.6"},
    },
    "a4_writer_thinking": {
        "answers": {"WRITER_THINKING": "false"},
        "thinks": {"WRITER_THINKING": "true"},
    },
    # Local only. Both models get the 14B's sampling (its Modelfile), so only the size differs: qwen3:8b from
    # Ollama's library would otherwise use top_p 0.95 and no repeat penalty. The common fact judge stays on
    # .env's model (qwen3:14b) for both, so both are judged alike.
    "a5_model_size": {
        "qwen3_14b": {"OLLAMA_MODEL_NAME": "qwen3:14b", **SAMPLING_OF_THE_14B},
        "qwen3_8b": {"OLLAMA_MODEL_NAME": "qwen3:8b", **SAMPLING_OF_THE_14B},
    },
}

MAX_ATTEMPTS = 12              # per run; a provider's daily quota can take several waits
INTERNET_CHECK = ("duckduckgo.com", 443)
INTERNET_RETRY_SECONDS = 300
WRITTEN_OFFLINE = "Web search unavailable"      # the Researcher's warning when it could not search
_RATE_LIMIT_WAIT = re.compile(r"asks to wait (\d+) min")
_UNSOURCED = re.compile(r"(\d+) of (\d+) facts have no source")
_UNRESOLVED_FACT = re.compile(r"Fact check|wrong_fact")     # the classic writer lists several in one warning
RATINGS = ("funny", "makes_sense")


@dataclass
class Study:
    name: str
    provider: str
    repeats: int

    @property
    def settings(self) -> Dict[str, Dict[str, str]]:
        return STUDIES[self.name]

    @property
    def folder(self) -> str:
        return os.path.join(ROOT, "docs", "ablations", self.name, self.provider)

    def result_file(self, setting: str, run: int) -> str:
        return os.path.join(self.folder, f"{setting}_run{run}.json")

    def log_file(self, setting: str, run: int) -> str:
        return os.path.join(ROOT, "outputs", "ablations", self.name, self.provider, f"{setting}_run{run}.log")


# --- running --------------------------------------------------------------------

def topics() -> List[str]:
    with open(os.path.join(ROOT, TOPICS_FILE), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def run_all(study: Study) -> None:
    for setting, run in run_order(study):
        path = study.result_file(setting, run)
        for _ in range(MAX_ATTEMPTS):
            forget_scripts_written_offline(study, setting, path)
            if is_finished(path):
                print(f"{setting} run {run}: written", flush=True)
                break
            if needs_internet(study, setting):
                wait_for_internet()
            run_one(study, setting, run)
            wait_for_rate_limit(path)


def run_order(study: Study) -> List[tuple]:
    """(setting, run) pairs: alternating on Groq; locally, the settings that work offline first."""
    runs = range(1, study.repeats + 1)
    if study.provider == "groq":
        return [(setting, run) for run in runs for setting in study.settings]
    offline_first = sorted(study.settings, key=lambda setting: needs_internet(study, setting))
    return [(setting, run) for setting in offline_first for run in runs]


def needs_internet(study: Study, setting: str) -> bool:
    """Groq is in the cloud, and both rooms search the web for their facts."""
    from config.settings import settings

    writer = study.settings[setting].get("SCRIPT_WRITER", settings.SCRIPT_WRITER)
    return study.provider == "groq" or writer in ROOMS


def wait_for_internet() -> None:
    told = False
    while True:
        try:
            socket.create_connection(INTERNET_CHECK, timeout=5).close()
            return
        except OSError:
            if not told:
                print("offline: waiting for the internet before the next run", flush=True)
                told = True
            time.sleep(INTERNET_RETRY_SECONDS)


def forget_scripts_written_offline(study: Study, setting: str, path: str) -> None:
    """A room's script whose research could not search the web is not the room being tested:
    mark it failed, so the next attempt writes it again."""
    rows = load_rows(path)
    if not rows or not needs_internet(study, setting):
        return
    offline = [row for row in rows if row.get("ok") and any(WRITTEN_OFFLINE in w for w in row.get("warnings", []))]
    for row in offline:
        row.update(ok=False, error="written without web search; to be written again online")
        print(f"{setting}: {row['topic']} was written offline; it will be written again", flush=True)
    if offline:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)


def is_finished(path: str) -> bool:
    """A run is finished once every topic has a script."""
    rows = load_rows(path) or []
    return sum(1 for row in rows if row.get("ok")) == len(topics())


def wait_for_rate_limit(path: str) -> None:
    """Sleep as long as the provider asked, if any topic of the run failed on its rate limit."""
    asked = []
    for row in load_rows(path) or []:
        found = _RATE_LIMIT_WAIT.search(row.get("error", ""))
        if found:
            asked.append(int(found.group(1)))
    if asked:
        minutes = max(asked) + 1
        print(f"rate limit: waiting {minutes} min before retrying the failed topics", flush=True)
        time.sleep(minutes * 60)


def run_one(study: Study, setting: str, run: int) -> None:
    os.makedirs(study.folder, exist_ok=True)
    os.makedirs(os.path.dirname(study.log_file(setting, run)), exist_ok=True)
    environment = {**os.environ, **PROVIDERS[study.provider], **study.settings[setting], "PYTHONWARNINGS": "ignore"}
    command = [sys.executable, os.path.join("scripts", "evaluate.py"), "--dry-run", "--resume", "--file", TOPICS_FILE,
               "--out", study.result_file(setting, run)]
    print(f"{setting} run {run}: writing {len(topics())} scripts (log: {study.log_file(setting, run)})", flush=True)
    with open(study.log_file(setting, run), "a", encoding="utf-8") as log:      # a retry adds to the log
        subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)


# --- summarising ----------------------------------------------------------------

def load_rows(path: str) -> Optional[List[dict]]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def written_rows(study: Study, setting: str) -> List[dict]:
    """Every row of every run of `setting`, each marked with its run."""
    rows = []
    for run in range(1, study.repeats + 1):
        for row in load_rows(study.result_file(setting, run)) or []:
            rows.append({**row, "run": run})
    return rows


def unsourced_share(row: dict) -> Optional[float]:
    for warning in row.get("warnings", []):
        found = _UNSOURCED.search(warning)
        if found:
            return int(found.group(1)) / int(found.group(2))
    return 0.0 if row.get("writer") in ROOMS else None


def measures(row: dict) -> Dict[str, Optional[float]]:
    """What one written script is measured on."""
    stages = row["issues_per_stage"]
    return {
        "draft_issues": stages[0] if stages else None,
        "issues_left": len(row["structure_issues_left"]),
        "facts_unresolved": sum(len(_UNRESOLVED_FACT.findall(warning)) for warning in row["facts_unresolved"]),
        "revisions": max(len(stages) - 1, 0),
        "minutes": row["seconds"] / 60,
        "words_per_line": row["words"] / row["lines"] if row["lines"] else None,
        "unsourced_facts": unsourced_share(row),
        "common_fact_findings": row.get("common_fact_findings"),
    }


def script_id(setting: str, row: dict) -> str:
    return f"{setting}/run{row['run']}/{row['topic']}"


def judge_facts(study: Study) -> None:
    """One fact check, the same for every setting, of each finished script's spoken lines.
    Saved after every script, and never repeated for a script already judged."""
    os.environ.update(PROVIDERS[study.provider])
    from core.fact_check import FactChecker
    from providers.llm.factory import chat_model

    path = os.path.join(study.folder, "judged.json")
    judged = load_rows(path) or {}
    checker = FactChecker(chat_model(temperature=0.2, thinking=True))
    for setting in study.settings:
        for row in written_rows(study, setting):
            if not row.get("ok") or script_id(setting, row) in judged:
                continue
            findings = checker.find_problems(spoken_script(row))
            judged[script_id(setting, row)] = findings
            print(f"judged {script_id(setting, row)}: {len(findings)} finding(s)", flush=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(judged, f, indent=2, ensure_ascii=False)


def spoken_script(row: dict):
    """The spoken lines evaluate.py saved ("dwight: text"), as a script the fact checker can read."""
    from core.script_model import DialogueLine, DialogueScript

    lines = []
    for saved in row["script"]:
        speaker, text = saved.split(": ", 1)
        lines.append(DialogueLine(speaker, "neutral", text))
    return DialogueScript(row["topic"], row["cast"].split("+"), row["topic"], lines)


def common_fact_findings(study: Study, setting: str, row: dict) -> Optional[int]:
    judged = load_rows(os.path.join(study.folder, "judged.json")) or {}
    findings = judged.get(script_id(setting, row))
    return None if findings is None else len(findings)


def mean(values: List[Optional[float]]) -> Optional[float]:
    present = [value for value in values if value is not None]
    return round(statistics.mean(present), 2) if present else None


def summarise(study: Study) -> dict:
    summary = {}
    for setting in study.settings:
        rows = written_rows(study, setting)
        ok = [row for row in rows if row.get("ok")]
        for row in ok:
            row["common_fact_findings"] = common_fact_findings(study, setting, row)
        per_script = [measures(row) for row in ok]
        entry = {"scripts_written": len(ok), "scripts_failed": len(rows) - len(ok)}
        for name in (per_script[0] if per_script else {}):
            entry[name] = mean([m[name] for m in per_script])
            entry[f"{name}_per_run"] = [mean([measures(row)[name] for row in ok if row["run"] == run])
                                        for run in range(1, study.repeats + 1)]
        entry["errors"] = [f"{row['topic']}: {row['error']}" for row in rows if not row.get("ok")]
        summary[setting] = entry
    scores = blind_scores(study)
    for setting, ratings in scores.items():
        summary[setting].update(ratings)
    with open(os.path.join(study.folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def print_summary(summary: dict) -> None:
    names = [name for name in next(iter(summary.values())) if not name.endswith("_per_run") and name != "errors"]
    print(f"\n{'':24s}" + "".join(f"{setting:>16s}" for setting in summary))
    for name in names:
        print(f"{name:24s}" + "".join(f"{str(entry.get(name)):>16s}" for entry in summary.values()))
    for setting, entry in summary.items():
        for error in entry["errors"]:
            print(f"  {setting} failed: {error[:120]}")


MEASURE_LABELS = {
    "scripts_written": "scripts written",
    "scripts_failed": "scripts that failed",
    "draft_issues": "hard-rule issues in the first draft",
    "issues_left": "hard-rule issues left in the final script",
    "facts_unresolved": "factual problems the writer left unresolved (its own reviewer)",
    "common_fact_findings": "factual problems found by the common fact check",
    "revisions": "whole-script revisions",
    "minutes": "minutes per script",
    "words_per_line": "words per line",
    "unsourced_facts": "share of the fact sheet with no source",
    "rated_funny": "funny, owner's blind rating (1-5)",
    "rated_makes_sense": "makes sense, owner's blind rating (1-5)",
    "rated_scripts": "scripts rated",
}


def markdown_table(summary: dict) -> str:
    """The summary as a table for docs/ABLATIONS.md: each mean, with each run's own mean after it."""
    settings = list(summary)
    rows = ["| | " + " | ".join(f"`{setting}`" for setting in settings) + " |",
            "|---|" + "---|" * len(settings)]
    for name, label in MEASURE_LABELS.items():
        cells = []
        for setting in settings:
            value = summary[setting].get(name)
            per_run = summary[setting].get(f"{name}_per_run")
            cell = "n/a" if value is None else str(value)
            if value is not None and per_run:
                cell += " (" + " / ".join("n/a" if run is None else str(run) for run in per_run) + ")"
            cells.append(cell)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


# --- blind ratings --------------------------------------------------------------

def write_rating_sheet(study: Study) -> None:
    """Every written script under a code, shuffled within its topic; the key goes in its own file.
    An existing sheet is kept, so ratings already given stay attached to the right script."""
    key_path = os.path.join(study.folder, "blind_key.json")
    if os.path.isfile(key_path):
        return
    scripts = [(setting, row) for setting in study.settings for row in written_rows(study, setting) if row.get("ok")]
    shuffle = random.Random(os.urandom(16))
    shuffle.shuffle(scripts)
    scripts.sort(key=lambda pair: topics().index(pair[1]["topic"]))       # stable: still shuffled within a topic
    key, sheet = {}, [f"# Blind rating sheet: {study.name} ({study.provider})\n",
                      "Rate each script 1-5 in ratings.csv: **funny** (would you keep watching?) and "
                      "**makes_sense** (does each line follow, and is it clear?). Do not open blind_key.json first.\n"]
    for number, (setting, row) in enumerate(scripts, 1):
        code = f"S{number:02d}"
        key[code] = {"setting": setting, "run": row["run"], "topic": row["topic"]}
        sheet.append(f"## {code}: {row['topic']} ({row['cast']})\n")
        sheet.extend(f"{number_}. {line}" for number_, line in enumerate(row["script"], 1))
        sheet.append("")
    with open(os.path.join(study.folder, "rating_sheet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(sheet))
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    with open(os.path.join(study.folder, "ratings.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["code", *RATINGS])
        writer.writerows([code, "", ""] for code in key)


def blind_scores(study: Study) -> Dict[str, Dict[str, Optional[float]]]:
    """The owner's mean ratings per setting, once ratings.csv has any."""
    ratings_path = os.path.join(study.folder, "ratings.csv")
    key_path = os.path.join(study.folder, "blind_key.json")
    if not (os.path.isfile(ratings_path) and os.path.isfile(key_path)):
        return {}
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    with open(ratings_path, encoding="utf-8") as f:
        rated = [row for row in csv.DictReader(f) if all(row.get(name, "").strip() for name in RATINGS)]
    scores = {}
    for setting in study.settings:
        mine = [row for row in rated if key[row["code"]]["setting"] == setting]
        scores[setting] = {f"rated_{name}": mean([float(row[name]) for row in mine]) for name in RATINGS}
        scores[setting]["rated_scripts"] = len(mine)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=list(STUDIES))
    parser.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--summary", action="store_true", help="only summarise what is written so far")
    parser.add_argument("--scores", action="store_true", help="summarise, including the blind ratings")
    parser.add_argument("--markdown", action="store_true", help="print the summary as a table for docs/ABLATIONS.md")
    args = parser.parse_args()
    study = Study(args.study, args.provider, args.repeats)
    if not (args.summary or args.scores):
        run_all(study)
        write_rating_sheet(study)       # first, so the owner can rate while the fact check runs
        judge_facts(study)
    summary = summarise(study)
    if args.markdown:
        print(markdown_table(summary))
    else:
        print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
