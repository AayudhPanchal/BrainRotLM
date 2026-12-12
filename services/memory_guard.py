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


MIN_FREE_GB = 3.0           # below this a stage does not start: the run stops and can be resumed later


class LowMemory(RuntimeError):
    """Too little free RAM to start the next stage safely."""


def require_free_ram(stage: str, needed_gb: float = MIN_FREE_GB) -> None:
    """Stop before `stage` if less than `needed_gb` of RAM is free (finished work is cached, so a re-run resumes)."""
    free = free_ram_gb()
    log.info(f"Free RAM before {stage}: {free:.1f} GB")
    if free < needed_gb:
        raise LowMemory(f"Only {free:.1f} GB of RAM is free before {stage} (needs {needed_gb:.0f} GB). "
                        f"Close some programs and run again; finished stages are reused.")


def free_memory() -> None:
    """Release what the last stage left behind: Python garbage and PyTorch's cached GPU memory."""
    import gc

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
