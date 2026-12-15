"""
Interrupted-job recovery.

Writing a script takes up to half an hour. A ReelJob saves the script's progress in its own
folder, so running the same request again continues where the last run stopped:

    draft.json          the best draft so far, while the classic writer is still revising it
    writers_room.json   everything the writers' room has made so far, while it is still writing
    script.json         the finished script, until the reel is rendered

Voices, pictures and cards have their own caches, so they are not repeated either.
"""

import hashlib
import json
import logging
import os
from typing import Optional

from core.script_model import DialogueScript

log = logging.getLogger(__name__)


class ReelJob:

    def __init__(self, jobs_dir: str, name: str, request: dict):
        fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:10]
        self.directory = os.path.join(jobs_dir, f"{name}_{fingerprint}")
        os.makedirs(self.directory, exist_ok=True)
        self._draft = os.path.join(self.directory, "draft.json")
        self._script = os.path.join(self.directory, "script.json")
        self.room_progress = os.path.join(self.directory, "writers_room.json")

    def path(self, filename: str) -> str:
        return os.path.join(self.directory, filename)

    def saved_draft(self) -> Optional[DialogueScript]:
        return _load(self._draft)

    def saved_script(self) -> Optional[DialogueScript]:
        return _load(self._script)

    def save_draft(self, script: DialogueScript) -> None:
        _save(script, self._draft)

    def save_script(self, script: DialogueScript) -> None:
        _save(script, self._script)

    def start_over(self) -> None:
        """Forget saved progress: the reel is finished, or a fresh one was asked for."""
        for path in (self._draft, self._script, self.room_progress):
            if os.path.isfile(path):
                os.remove(path)


def _save(script: DialogueScript, path: str) -> None:
    """Written to one side first, so an interruption never leaves half a file behind."""
    unfinished = path + ".tmp"
    script.to_json(unfinished)
    os.replace(unfinished, path)


def _load(path: str) -> Optional[DialogueScript]:
    if not os.path.isfile(path):
        return None
    try:
        return DialogueScript.from_json(path)
    except (ValueError, KeyError, TypeError) as e:
        log.warning(f"Ignoring unreadable progress file {path}: {e}")
        return None
