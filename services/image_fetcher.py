"""
Finds a picture for an image card: DuckDuckGo image search, ranked and checked,
downloaded into a cache so re-renders don't search again.
"""

import json
import logging
import os
import re
import time
from typing import Callable, List, Optional

import requests
from ddgs import DDGS
from PIL import Image

from services import image_ranking

log = logging.getLogger(__name__)

MAX_QUERY_WORDS = 6          # long queries return worse results and hit rate limits sooner
SEARCH_RESULTS = 10
SEARCH_RETRIES = 3           # DuckDuckGo rate-limits aggressively; waits 5 s, 12 s, 31 s
DOWNLOAD_CANDIDATES = 5
DOWNLOAD_TIMEOUT = 10
DUPLICATE_HASH_DISTANCE = 6
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                 "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
EXTENSIONS = {"png": ".png", "webp": ".webp", "jpeg": ".jpg", "jpg": ".jpg"}

Chooser = Callable[[List[dict]], List[dict]]


class ImageFetcher:
    """Never shows the same picture twice in one reel: checked by URL and by perceptual
    hash, since many sites host identical diagrams under different URLs."""

    def __init__(self, cache_dir: str = "public/media/images", judge=None, vision=None):
        self.cache_dir = cache_dir
        self.judge = judge     # optional ImageJudge: does the result's title match the concept?
        self.vision = vision   # optional ImageVerifier: is the picture a figure, not a photo/meme?
        self._used_urls: set = set()
        self._used_hashes: list = []
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_visual_card(self, query: str, caption: str = "", topic: str = "", context: str = "") -> Optional[str]:
        """A captioned card for `query`, trying broader queries if it finds nothing.
        A cached download is reused when it still passes every check."""
        from services.visual_cards import image_card

        concept = caption or query
        choose = (lambda results: self.judge.choose(results, concept, context)) if self.judge else None
        for candidate in _candidate_queries(query, topic):
            picture = self._cached_picture(candidate, choose) or self.fetch_image(candidate, choose, concept)
            if picture:
                card = image_card(picture, caption, os.path.join(self.cache_dir, "cards"))
                if card:
                    return card
            time.sleep(1)
        return None

    def fetch_image(self, query: str, choose: Optional[Chooser] = None, concept: str = "") -> Optional[str]:
        """Search, rank and download the first usable picture for `query`; None if there is none."""
        query = " ".join(query.split()[:MAX_QUERY_WORDS])
        if not query:
            return None
        log.info(f"Searching for image: '{query}'")
        results = _search(query)
        if results and choose:
            results = choose(results)
        if not results:
            log.warning(f"No suitable image results for: '{query}'")
            return None

        for result in results[:DOWNLOAD_CANDIDATES]:
            path = self._download_if_usable(result, query, concept or query)
            if path:
                return path
        log.warning(f"All download attempts failed for query: '{query}'")
        return None

    def _download_if_usable(self, result: dict, query: str, concept: str) -> Optional[str]:
        url = result.get("image", "")
        if not url or url in self._used_urls:
            return None
        try:
            path = self._download(url, query)
        except Exception as e:
            log.warning(f"Failed to download/validate image: {e}")
            return None
        if not path:
            return None
        if self.vision and not self.vision.accepts(path, concept):
            return None
        if self._is_duplicate(path):
            log.info("Skipping a picture already used in this reel")
            return None
        self._used_urls.add(url)
        _write_metadata(path, result)
        log.info(f"Downloaded image to: {path}")
        return path

    def _download(self, url: str, query: str) -> Optional[str]:
        """Save the picture at `url` into the cache; None for formats a card can't show (GIF)."""
        response = requests.get(url, timeout=DOWNLOAD_TIMEOUT, headers=BROWSER_HEADERS, stream=True)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "gif" in content_type:
            return None
        extension = next((ext for name, ext in EXTENSIONS.items() if name in content_type), ".jpg")
        path = self._cache_path(query, extension)
        with open(path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        with Image.open(path) as img:
            img.verify()
        return path

    def _cached_picture(self, query: str, choose: Optional[Chooser]) -> Optional[str]:
        for extension in (".jpg", ".png", ".webp"):
            path = self._cache_path(query, extension)
            if self._cached_is_usable(path, query, choose):
                return path
        return None

    def _cached_is_usable(self, path: str, query: str, choose: Optional[Chooser] = None) -> bool:
        """Only a download with metadata can be re-ranked and re-judged, so only that is reused."""
        if not os.path.isfile(path) or not os.path.isfile(path + ".json"):
            return False
        with open(path + ".json", encoding="utf-8") as f:
            metadata = json.load(f)
        if not image_ranking.rank([metadata], query):
            return False
        if choose and not choose([metadata]):
            return False
        if self.vision and not self.vision.accepts(path, query):
            return False
        return not self._is_duplicate(path)

    def _is_duplicate(self, path: str) -> bool:
        """True if this picture looks like one already used; otherwise remember it."""
        try:
            picture_hash = image_ranking.average_hash(path)
        except Exception:
            return False
        if any(image_ranking.hamming(picture_hash, used) <= DUPLICATE_HASH_DISTANCE for used in self._used_hashes):
            return True
        self._used_hashes.append(picture_hash)
        return False

    def _cache_path(self, query: str, extension: str) -> str:
        safe_name = re.sub(r"[^\w]", "_", " ".join(query.split()[:MAX_QUERY_WORDS]))[:30]
        return os.path.join(self.cache_dir, f"content_{safe_name}{extension}")


def _candidate_queries(query: str, topic: str) -> List[str]:
    """The query, then the query as a diagram, then the topic as a diagram."""
    candidates = [query, _as_diagram(query), _as_diagram(" ".join(topic.split()[:4]))]
    return list(dict.fromkeys(c for c in candidates if c))


def _as_diagram(query: str) -> str:
    query = query.strip()
    if not query or query.lower().endswith("diagram"):
        return query
    return f"{query} diagram"


def _search(query: str) -> List[dict]:
    """Ranked DuckDuckGo image results, retrying with backoff when rate-limited."""
    for attempt in range(SEARCH_RETRIES + 1):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(query, max_results=SEARCH_RESULTS, safesearch="moderate"))
            return image_ranking.rank(results, query)
        except Exception as e:
            log.warning(f"DuckDuckGo search attempt {attempt + 1} failed: {e}")
            if attempt < SEARCH_RETRIES:
                wait = int(5 * 2.5 ** attempt)
                log.info(f"Retrying in {wait}s...")
                time.sleep(wait)
    return []


def _write_metadata(path: str, result: dict) -> None:
    """Remember what the file is, so a cached copy can be re-checked for relevance."""
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump({k: result.get(k, "") for k in ("title", "url", "image")}, f)
