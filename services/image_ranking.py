"""
Choose the best image-search result for an explainer card.

Search engines return a mix of on-topic diagrams, loosely related photos and
watermarked stock images. Each result is scored on:

    relevance   how many of the query's key words appear in its title / URL
    off-topic   penalty for titles full of other concepts
    diagram     whether it looks like a diagram, chart or figure
    size        bigger images stay sharp on a 1080 px wide card

Watermarked stock sites and unusable sizes/shapes are rejected outright.
"""

import math
import re
from typing import Dict, List, Optional, Tuple

# Their previews are watermarked, which looks terrible on screen.
WATERMARKED_DOMAINS = (
    "shutterstock", "alamy", "istockphoto", "gettyimages", "dreamstime",
    "depositphotos", "123rf", "stock.adobe", "vectorstock", "canstockphoto", "pond5",
)
DIAGRAM_WORDS = ("diagram", "chart", "flowchart", "graph", "architecture", "visualization",
                 "visualisation", "illustration", "figure", "infographic", "schematic", "table")
STOP_WORDS = {"a", "an", "the", "of", "and", "or", "in", "on", "for", "to", "with", "how", "what",
              "diagram", "visualization", "flowchart", "infographic", "formula", "architecture"}

MIN_W, MIN_H = 400, 250
MIN_RELEVANCE = 0.25          # share at least one key word of a typical 3-4 word query
ASPECT_RANGE = (0.6, 2.6)


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _stem(word: str) -> str:
    """Very light stemming so 'tables' matches 'table' and 'hashing' matches 'hash'."""
    for suffix in ("ing", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _size(result: Dict) -> Tuple[int, int]:
    try:
        return int(result.get("width") or 0), int(result.get("height") or 0)
    except (TypeError, ValueError):
        return 0, 0


def rejection_reason(result: Dict) -> Optional[str]:
    url = (result.get("image", "") + " " + result.get("url", "")).lower()
    if any(domain in url for domain in WATERMARKED_DOMAINS):
        return "watermarked stock site"
    w, h = _size(result)
    if w and h:
        if w < MIN_W or h < MIN_H:
            return "too small"
        if not ASPECT_RANGE[0] <= w / h <= ASPECT_RANGE[1]:
            return "extreme shape"
    return None


def relevance(result: Dict, query: str) -> float:
    """Fraction of the query's key words found in the result's title, page URL or image URL."""
    keywords = {_stem(t) for t in _tokens(query) if t not in STOP_WORDS}
    haystack = {_stem(t) for t in _tokens(result.get("title", "") + " " + result.get("url", "")
                                          + " " + result.get("image", ""))}
    return len(keywords & haystack) / len(keywords) if keywords else 0.0


def score(result: Dict, query: str) -> float:
    keywords = {_stem(t) for t in _tokens(query) if t not in STOP_WORDS}
    match = relevance(result, query)

    # Titles packed with other concepts ("Find Minimum in Rotated Sorted Array ...")
    # are usually about something else; focused titles mean focused images.
    title_words = {_stem(t) for t in _tokens(result.get("title", ""))} - STOP_WORDS - set(DIAGRAM_WORDS)
    off_topic = min(1.0, 0.12 * len(title_words - keywords))

    title = result.get("title", "").lower()
    diagram = 1.0 if any(word in title for word in DIAGRAM_WORDS) else 0.0

    w, h = _size(result)
    size = min(1.0, math.log10(max(w * h, 1)) / 6.3) if w and h else 0.4  # 1400x1400 ~ 1.0

    return 3.0 * match - off_topic + 1.0 * diagram + 1.0 * size


def rank(results: List[Dict], query: str) -> List[Dict]:
    """Usable results, best first. A result sharing no key word with the query is
    rejected: an unrelated picture is worse than the keypoint-card fallback."""
    usable = [r for r in results if rejection_reason(r) is None and relevance(r, query) >= MIN_RELEVANCE]
    return sorted(usable, key=lambda r: score(r, query), reverse=True)


def average_hash(path: str, size: int = 8) -> int:
    """64-bit perceptual hash: near-identical pictures get near-identical hashes."""
    from PIL import Image
    with Image.open(path) as img:
        small = img.convert("L").resize((size, size), Image.LANCZOS)
        pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    return sum(1 << i for i, px in enumerate(pixels) if px > mean)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
