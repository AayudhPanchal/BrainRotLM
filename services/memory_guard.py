"""Checks free RAM before a stage that needs a lot of it, so a reel does not die half-way through."""

import logging

import psutil

log = logging.getLogger(__name__)

PICTURE_MODEL_GB = 3.0      # SDXL-Turbo's parts go straight to the GPU; RAM only holds what is being read


def free_ram_gb() -> float:
    return psutil.virtual_memory().available / 1024 ** 3


def has_room_for(what: str, needed_gb: float) -> bool:
    free = free_ram_gb()
    if free >= needed_gb:
        return True
    log.warning(f"Skipping {what}: it needs {needed_gb:.0f} GB of free RAM and only {free:.1f} GB is free. "
                f"Close some programs and run again to include it.")
    return False
