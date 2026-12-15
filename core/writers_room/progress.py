"""What a room records while it works: its state after every step, and one log row per version of the script."""

import logging
import os
from typing import List, Optional, Type, TypeVar

from pydantic import BaseModel

from core.script_model import DialogueScript

log = logging.getLogger(__name__)

State = TypeVar("State", bound=BaseModel)


def save_progress(state: BaseModel, path: str) -> None:
    """Written to one side first, so an interruption never leaves half a file behind."""
    unfinished = path + ".tmp"
    with open(unfinished, "w", encoding="utf-8") as f:
        f.write(state.model_dump_json(indent=2))
    os.replace(unfinished, path)


def load_progress(schema: Type[State], path: Optional[str]) -> Optional[State]:
    """The state an interrupted run saved at `path`, or None if there is none to continue from."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            state = schema.model_validate_json(f.read())
    except ValueError as e:
        log.warning(f"Ignoring unreadable progress file {path}: {e}")
        return None
    log.info(f"Continuing an interrupted script from {path}")
    return state


def report_stage(stage: str, script: DialogueScript, issues: List[str]) -> None:
    """One row per stage, in the form scripts/evaluate.py reads."""
    log.info(f"{stage}: {len(script.lines)} lines, {script.word_count} words, "
             f"{len(script.visuals)} visuals, {len(issues)} issue(s)")
    for issue in issues:
        log.info(f"  - {issue}")
