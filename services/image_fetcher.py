import logging
import json
import os
import re
import time
import requests
from typing import Optional

from PIL import Image
from ddgs import DDGS

from services import image_ranking

log = logging.getLogger(__name__)


class ImageFetcher:
    """
    Service responsible for:
    1. Extracting keywords from subtitle text using YAKE
    2. Fetching a relevant image from the internet via DuckDuckGo
    3. Preprocessing the image into a styled card (white rounded corners + shadow)
    
    The fetched image represents the *content* being discussed in the video.
    Character avatars are handled separately by the VideoGenerator.
    """

    def __init__(self, cache_dir: str = "public/media/images", judge=None, vision=None):
        """
        Args:
            cache_dir: Directory to store downloaded and processed images
        """
        self.cache_dir = cache_dir
        self.judge = judge    # optional services.image_judge.ImageJudge (title check)
        self.vision = vision  # optional services.image_vision.ImageVerifier (picture check)
        os.makedirs(self.cache_dir, exist_ok=True)
        # Never show the same picture twice in one reel: by URL and by perceptual hash
        # (many sites host identical diagrams under different URLs).
        self._used_urls: set = set()
        self._used_hashes: list = []
        
        log.info("Initialised ImageFetcher...")

    def fetch_image(self, query: str, max_retries: int = 3, choose=None, concept: str = "") -> Optional[str]:
        """Fetch one relevant image from the internet using DuckDuckGo image search.

        Args:
            query:       Search query string.
            max_retries: Total retry attempts on rate-limit (default 3).
            choose:      Optional callable that filters/re-orders the ranked results.
            concept:     What the picture must show (for the visual check).

        Returns:
            Path to the downloaded image file, or None if all attempts failed.
        """
        if not query:
            log.warning("Warning: Empty search query, skipping image fetch")
            return None

        # Cap query to 6 words — long queries hit DDG rate limits more often
        # and return worse results anyway.
        query = " ".join(query.split()[:6])

        log.info(f"Searching for image: '{query}'")

        results = []
        # Exponential backoff: 5s, 12s, 25s, 52s between retries
        for retry in range(max_retries + 1):
            try:
                with DDGS() as ddgs:
                    results = image_ranking.rank(list(ddgs.images(
                        query,
                        max_results=10,
                        safesearch="moderate",
                    )), query)
                if results:
                    break  # success
            except Exception as e:
                log.warning(f"DuckDuckGo search attempt {retry + 1} failed: {e}")
                if retry < max_retries:
                    wait_time = int(5 * (2.5 ** retry))  # 5s, 12s, 31s
                    log.info(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    return None

        if results and choose:
            results = choose(results)
        if not results:
            log.warning(f"No suitable image results for: '{query}'")
            return None

        # Try downloading from the results (skip failures)
        for attempt, result in enumerate(results[:5]):
            image_url = result.get("image", "")
            if not image_url or image_url in self._used_urls:
                continue

            try:
                log.info(f"Downloading image (attempt {attempt + 1}): {image_url[:80]}...")
                response = requests.get(
                    image_url,
                    timeout=10,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                                      "Chrome/120.0.0.0 Safari/537.36"
                    },
                    stream=True
                )
                response.raise_for_status()
                
                # Determine file extension from content type
                content_type = response.headers.get("Content-Type", "")
                ext = ".jpg"
                if "png" in content_type:
                    ext = ".png"
                elif "webp" in content_type:
                    ext = ".webp"
                elif "gif" in content_type:
                    continue  # Skip GIFs — they don't work well as static overlays

                # Save to cache directory
                safe_name = re.sub(r'[^\w]', '_', query)[:30]
                filename = f"content_{safe_name}{ext}"
                filepath = os.path.join(self.cache_dir, filename)

                with open(filepath, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                # Validate it's actually an image
                with Image.open(filepath) as img:
                    img.verify()
                if self.vision and not self.vision.accepts(filepath, concept or query):
                    continue
                if self._is_duplicate(filepath):
                    log.info("Skipping a picture already used in this reel")
                    continue
                self._used_urls.add(image_url)
                # Remember what this file is, so a cached copy can be re-checked for relevance.
                with open(filepath + ".json", "w", encoding="utf-8") as meta:
                    json.dump({k: result.get(k, "") for k in ("title", "url", "image")}, meta)

                log.info(f"Successfully downloaded image to: {filepath}")
                return filepath

            except Exception as e:
                log.warning(f"Failed to download/validate image: {e}")
                continue

        log.warning(f"All download attempts failed for query: '{query}'")
        return None

    def _cached_is_usable(self, path: str, query: str, choose=None) -> bool:
        """A cached download is reused only if it still passes ranking (and the judge,
        for this card) and isn't a repeat."""
        if not os.path.isfile(path) or not os.path.isfile(path + ".json"):
            return False   # no metadata (older cache): fetch again so ranking applies
        with open(path + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        if image_ranking.rank([meta], query) == []:
            return False
        if choose and choose([meta]) == []:
            return False
        if self.vision and not self.vision.accepts(path, query):
            return False
        return not self._is_duplicate(path)

    def _is_duplicate(self, path: str) -> bool:
        """True if this picture looks like one already used; otherwise remember it."""
        from services.image_ranking import average_hash, hamming
        try:
            h = average_hash(path)
        except Exception:
            return False
        if any(hamming(h, used) <= 6 for used in self._used_hashes):
            return True
        self._used_hashes.append(h)
        return False

    def get_visual_card(self, query: str, caption: str = "", topic: str = "", context: str = "") -> Optional[str]:
        """Fetch an image for *query* (with fallbacks) and fit it into a captioned card.

        Reuses a previously downloaded image for the same query, which saves
        DuckDuckGo requests (they rate-limit aggressively) on re-renders.
        """
        from services.visual_cards import image_card

        topic_short = " ".join(topic.split()[:4])
        candidates = [query, f"{query} diagram"] + ([f"{topic_short} diagram"] if topic_short else [])

        for cand in dict.fromkeys(c.strip() for c in candidates if c.strip()):
            safe_name = re.sub(r'[^\w]', '_', " ".join(cand.split()[:6]))[:30]
            cached = [os.path.join(self.cache_dir, f"content_{safe_name}{ext}") for ext in (".jpg", ".png", ".webp")]
            choose = (lambda rs: self.judge.choose(rs, caption or query, context)) if self.judge else None
            raw = next((p for p in cached if self._cached_is_usable(p, cand, choose)), None)
            raw = raw or self.fetch_image(cand, choose=choose, concept=caption or query)
            if raw:
                card = image_card(raw, caption, os.path.join(self.cache_dir, "cards"))
                if card:
                    return card
            time.sleep(1)
        return None
