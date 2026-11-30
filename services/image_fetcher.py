import logging
import json
import os
import re
import time
import requests
from dataclasses import dataclass
from typing import Optional, List

import yake
from PIL import Image, ImageDraw, ImageOps
from ddgs import DDGS

from services import image_ranking

log = logging.getLogger(__name__)


@dataclass
class ImageCue:
    """Represents a timed image overlay cue for the video."""
    start_time: float
    end_time: float
    search_query: str
    local_path: Optional[str] = None
    processed_path: Optional[str] = None


class ImageFetcher:
    """
    Service responsible for:
    1. Extracting keywords from subtitle text using YAKE
    2. Fetching a relevant image from the internet via DuckDuckGo
    3. Preprocessing the image into a styled card (white rounded corners + shadow)
    
    The fetched image represents the *content* being discussed in the video.
    Character avatars are handled separately by the VideoGenerator.
    """

    def __init__(self, cache_dir: str = "public/media/images", judge=None):
        """
        Args:
            cache_dir: Directory to store downloaded and processed images
        """
        self.cache_dir = cache_dir
        self.judge = judge  # optional services.image_judge.ImageJudge
        os.makedirs(self.cache_dir, exist_ok=True)
        # Never show the same picture twice in one reel: by URL and by perceptual hash
        # (many sites host identical diagrams under different URLs).
        self._used_urls: set = set()
        self._used_hashes: list = []
        
        # YAKE keyword extractor — lightweight, unsupervised, no GPU needed
        self.kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=2,          # max n-gram size (bigrams capture better context)
            dedupLim=0.5, # deduplication threshold
            top=3,        # return top 3 keywords
            features=None
        )
        log.info("Initialised ImageFetcher...")

    def extract_keywords(self, text: str) -> str:
        """Extract the most relevant search query from the full subtitle text.
        
        Uses YAKE to identify key phrases, then combines the top results
        into a single search query string.
        
        Args:
            text: Full subtitle/narration text
            
        Returns:
            A search query string suitable for image search
        """
        if not text or not text.strip():
            return ""

        # Clean the text — remove excessive whitespace and special chars
        cleaned = re.sub(r'\s+', ' ', text).strip()
        
        # Extract keywords using YAKE (lower score = more relevant)
        keywords = self.kw_extractor.extract_keywords(cleaned)
        
        if not keywords:
            # Fallback: use first few meaningful words
            words = [w for w in cleaned.split() if len(w) > 3]
            return " ".join(words[:3])
        
        # Combine top keywords into a search query
        # YAKE returns (keyword, score) tuples sorted by score (lower = better)
        top_phrases = [kw for kw, score in keywords[:2]]
        
        # Deduplicate words across phrases while preserving order
        seen_words = set()
        query_words = []
        for phrase in top_phrases:
            for word in phrase.split():
                word_lower = word.lower()
                if word_lower not in seen_words:
                    seen_words.add(word_lower)
                    query_words.append(word)
        query = " ".join(query_words)
        
        log.info(f"Extracted search query: '{query}' from text ({len(cleaned)} chars)")
        return query

    def fetch_image(self, query: str, max_retries: int = 3, choose=None) -> Optional[str]:
        """Fetch one relevant image from the internet using DuckDuckGo image search.

        Args:
            query:       Search query string.
            max_retries: Total retry attempts on rate-limit (default 3).
            choose:      Optional callable that filters/re-orders the ranked results.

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

    def preprocess_image(
        self,
        image_path: str,
        target_width: int = 920,
        target_height: int = 600,
        corner_radius: int = 18,
    ) -> Optional[str]:
        """Resize and crop a raw image for overlay — no white border, no card, no shadow.

        The image is center-cropped to fill the target dimensions exactly, then a
        rounded-corner alpha mask is applied so it blends cleanly against the video.

        Args:
            image_path:    Path to the source image.
            target_width:  Output pixel width.
            target_height: Output pixel height.
            corner_radius: Radius of rounded corners (0 = sharp).

        Returns:
            Path to the processed PNG (RGBA), or None on failure.
        """
        try:
            img = Image.open(image_path).convert("RGBA")
        except Exception as e:
            log.warning(f"Failed to open image {image_path}: {e}")
            return None

        # Center-crop to fill exactly target_width x target_height
        img = ImageOps.fit(img, (target_width, target_height), method=Image.LANCZOS)

        # Apply rounded-corner alpha mask
        if corner_radius > 0:
            mask = Image.new("L", (target_width, target_height), 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rounded_rectangle(
                [0, 0, target_width, target_height],
                radius=corner_radius,
                fill=255,
            )
            img.putalpha(mask)

        # Save
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        processed_path = os.path.join(self.cache_dir, f"{base_name}_raw.png")
        img.save(processed_path, "PNG")

        log.info(f"Processed image saved to: {processed_path}")
        return processed_path

    def get_content_image(self, subtitle_text: str) -> Optional[str]:
        """Full pipeline: extract keywords → fetch image → preprocess into card.
        
        This is the main entry point for the service.
        
        Args:
            subtitle_text: The full narration/subtitle text for the video
            
        Returns:
            Path to the processed card image ready for overlay, or None if any step fails
        """
        # Step 1: Extract search keywords
        query = self.extract_keywords(subtitle_text)
        if not query:
            log.warning("Could not extract keywords from subtitle text")
            return None

        # Step 2: Fetch image from the internet
        raw_image_path = self.fetch_image(query)
        if not raw_image_path:
            log.warning("Could not fetch an image for the extracted keywords")
            return None

        # Step 3: Preprocess into styled card
        card_image_path = self.preprocess_image(raw_image_path)
        if not card_image_path:
            log.warning("Could not preprocess the fetched image")
            return None

        return card_image_path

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
            raw = raw or self.fetch_image(cand, choose=choose)
            if raw:
                card = image_card(raw, caption, os.path.join(self.cache_dir, "cards"))
                if card:
                    return card
            time.sleep(1)
        return None

    def get_timed_content_images(
        self,
        script: str,
        audio_duration: float,
        topic: str = "",
        pre_queries: Optional[List[str]] = None,
        segment_count: int = 3,
    ) -> List[ImageCue]:
        """Split the script into segments and fetch a unique image for each.

        When *pre_queries* are supplied (generated by the LLM in the same call
        as the script), they are used directly as the primary search term for
        each segment — YAKE is skipped entirely.  YAKE + topic-prefix logic
        is retained as a fallback for when pre_queries is absent or a query fails.

        Args:
            script:         Full narration text.
            audio_duration: Total audio length in seconds.
            topic:          The original reel topic — used for fallback queries.
            pre_queries:    LLM-generated image search queries (one per segment).
            segment_count:  Number of image segments (default 3).

        Returns:
            List of ImageCue objects with timing and processed image paths.
        """
        words = script.split()
        num_words = len(words)
        if num_words == 0 or audio_duration <= 0:
            return []

        # Condense topic to at most 4 words for fallback use
        topic_prefix = " ".join(topic.strip().split()[:4]) if topic.strip() else ""

        per_word = audio_duration / num_words
        segment_size = num_words // segment_count

        # Normalise pre_queries: ensure it's a list of the right length
        llm_queries: List[str] = list(pre_queries) if pre_queries else []

        cues: List[ImageCue] = []
        seen_queries: set = set()

        for i in range(segment_count):
            start_idx = i * segment_size
            end_idx = (start_idx + segment_size) if i < segment_count - 1 else num_words
            segment_text = " ".join(words[start_idx:end_idx])
            start_time = start_idx * per_word
            end_time = end_idx * per_word

            log.info(f"[Segment {i+1}/{segment_count}] "
                  f"t={start_time:.1f}s-{end_time:.1f}s  "
                  f"({end_idx - start_idx} words)")

            # ── Build ordered query candidate list ─────────────────────────
            queries_to_try: List[str] = []

            # Tier 1: LLM-generated query (most trustworthy — specific & visual)
            if i < len(llm_queries):
                llm_q = llm_queries[i].strip()
                if llm_q and llm_q not in seen_queries:
                    queries_to_try.append(llm_q)
                    # Also try with "diagram" appended if the base fails
                    queries_to_try.append(llm_q + " diagram")

            # Tier 2: YAKE + topic prefix (context-aware statistical fallback)
            yake_query = self.extract_keywords(segment_text)
            if yake_query:
                combined = f"{topic_prefix} {yake_query}".strip() if topic_prefix else yake_query
                if combined not in seen_queries:
                    queries_to_try.append(combined)

            # Tier 3: Topic + longest content words from this segment
            content_words = [w for w in segment_text.split() if len(w) > 4][:4]
            if content_words:
                topic_plus_words = f"{topic_prefix} {' '.join(content_words)}".strip()
                if topic_plus_words not in seen_queries:
                    queries_to_try.append(topic_plus_words)

            # Tier 4: Topic alone — guaranteed on-subject if not specific
            if topic_prefix:
                queries_to_try.append(topic_prefix)
                queries_to_try.append(topic_prefix + " explained")
            else:
                queries_to_try.append(f"technology diagram {i+1}")

            # ── Try each candidate until one succeeds ──────────────────────
            raw_path = None
            used_query = None
            for candidate in queries_to_try:
                if not candidate.strip():
                    continue
                raw_path = self.fetch_image(candidate)
                if raw_path:
                    used_query = candidate
                    break
                time.sleep(1)  # rate-limit between attempts

            seen_queries.add(used_query or (queries_to_try[0] if queries_to_try else ""))

            card_path = None
            if raw_path:
                card_path = self.preprocess_image(
                    raw_path,
                    target_width=920,
                    target_height=600,
                )

            cue = ImageCue(
                start_time=start_time,
                end_time=end_time,
                search_query=used_query or (queries_to_try[0] if queries_to_try else ""),
                local_path=raw_path,
                processed_path=card_path,
            )
            cues.append(cue)
            log.warning(f"Image: {card_path or 'FAILED'}")

            # Brief pause between segments to avoid rate limiting
            if i < segment_count - 1:
                time.sleep(1)

        valid = [c for c in cues if c.processed_path]
        log.info(f"Fetched {len(valid)}/{segment_count} segment images successfully.")
        return cues
