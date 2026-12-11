#!/usr/bin/env python3
"""
Download every local model the pipeline uses (once; they are cached by Hugging Face),
and check each large file against its SHA-256.

    python scripts/download_models.py                 # TTS, Whisper, CLIP, SDXL-Turbo
    python scripts/download_models.py --ipv4          # if downloads stall or reset (broken IPv6 route)
    python scripts/download_models.py --writer        # also Qwen3-14B for Ollama, if `ollama pull` fails

The script writer is normally pulled by Ollama:  ollama pull qwen3:14b
--writer instead downloads the official Qwen3-14B GGUF from Hugging Face and imports it into
Ollama as qwen3:14b with config/ollama/qwen3.Modelfile (the chat template Ollama needs).
All repos are public, so downloads are anonymous (a stale login token can't break them).
See docs/DECISIONS.md, D4, for why each of these options exists.
"""

import argparse
import hashlib
import os
import socket
import subprocess
import sys
import tempfile
from typing import List, Optional

MODELS = {
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": None,                     # voice cloning
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": None,              # creates voices from descriptions
    "Systran/faster-whisper-base": None,                       # word timings + take QA
    "openai/clip-vit-base-patch32": ["*.json", "*.txt", "pytorch_model.bin"],   # picture checks
    # pictures: the diffusers folders only, not the 6.9 GB single-file checkpoint next to them
    "stabilityai/sdxl-turbo": ["*.json", "*.txt", "*/*fp16.safetensors", "tokenizer*/*"],
}
WRITER_REPO = "Qwen/Qwen3-14B-GGUF"
WRITER_FILE = "Qwen3-14B-Q4_K_M.gguf"
WRITER_NAME = "qwen3:14b"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELFILE_TEMPLATE = os.path.join(ROOT, "config", "ollama", "qwen3.Modelfile")
HASH_CHUNK = 16 * 1024 * 1024


def use_ipv4_only() -> None:
    """Resolve every host to IPv4 addresses only (the CDN reset or never answered over IPv6)."""
    resolve = socket.getaddrinfo

    def ipv4_only(host, *args, **kwargs):
        return [info for info in resolve(host, *args, **kwargs) if info[0] == socket.AF_INET]

    socket.getaddrinfo = ipv4_only


def download(repo: str, patterns: Optional[List[str]]) -> str:
    from huggingface_hub import snapshot_download

    print(f"{repo} ...", flush=True)
    path = snapshot_download(repo, allow_patterns=patterns, token=False)
    print(f"  -> {path}")
    return path


def corrupt_files(repo: str, patterns: Optional[List[str]]) -> List[str]:
    """Large (LFS) files whose bytes do not match their published SHA-256."""
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repo, files_metadata=True, token=False)
    bad = []
    for sibling in info.siblings:
        if not sibling.lfs or (patterns and not any(fnmatch(sibling.rfilename, p) for p in patterns)):
            continue
        path = hf_hub_download(repo, sibling.rfilename, revision=info.sha, token=False, local_files_only=True)
        if sha256_of(path) != sibling.lfs.sha256:
            bad.append(path)
    return bad


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_writer_into_ollama(gguf_path: str) -> None:
    with open(MODELFILE_TEMPLATE, encoding="utf-8") as f:
        modelfile = f"FROM {gguf_path}\n" + f.read()
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as f:
        f.write(modelfile)
    try:
        subprocess.run(["ollama", "create", WRITER_NAME, "-f", f.name], check=True)
    finally:
        os.remove(f.name)
    print(f"  imported into Ollama as {WRITER_NAME}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify the local models.")
    parser.add_argument("--ipv4", action="store_true", help="connect over IPv4 only")
    parser.add_argument("--writer", action="store_true",
                        help=f"also download {WRITER_FILE} and import it into Ollama as {WRITER_NAME}")
    args = parser.parse_args()

    if args.ipv4:
        os.environ["HF_HUB_DISABLE_XET"] = "1"      # plain HTTPS downloads, which honour the IPv4 setting
        use_ipv4_only()
    models = dict(MODELS)
    if args.writer:
        models[WRITER_REPO] = [WRITER_FILE]

    failed = []
    for repo, patterns in models.items():
        download(repo, patterns)
        bad = corrupt_files(repo, patterns)
        if bad:
            failed += bad
            print("  CORRUPT (delete these files and run again): " + ", ".join(bad))
        else:
            print("  checksums ok")
    if failed:
        return 1

    if args.writer:
        from huggingface_hub import hf_hub_download
        import_writer_into_ollama(hf_hub_download(WRITER_REPO, WRITER_FILE, token=False, local_files_only=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
