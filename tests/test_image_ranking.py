"""Image result ranking: relevance beats size, watermarks and bad shapes are rejected."""

import unittest

from services import image_ranking


def result(title, url="https://example.com/x", w=1200, h=800):
    return {"title": title, "url": url, "image": url + ".png", "width": w, "height": h}


class RankingTests(unittest.TestCase):

    def test_relevant_diagram_beats_bigger_unrelated_image(self):
        relevant = result("Sorted array binary search diagram", w=800, h=500)
        unrelated = result("Beautiful sunset over the ocean", w=4000, h=3000)
        ranked = image_ranking.rank([unrelated, relevant], "sorted array binary search diagram")
        self.assertIs(ranked[0], relevant)

    def test_watermarked_stock_sites_are_rejected(self):
        stock = result("Hash table diagram", url="https://www.shutterstock.com/image/123")
        self.assertEqual(image_ranking.rejection_reason(stock), "watermarked stock site")
        self.assertEqual(image_ranking.rank([stock], "hash table diagram"), [])

    def test_tiny_and_extreme_images_are_rejected(self):
        self.assertEqual(image_ranking.rejection_reason(result("x", w=200, h=150)), "too small")
        self.assertEqual(image_ranking.rejection_reason(result("x", w=3000, h=400)), "extreme shape")

    def test_unrelated_results_are_rejected(self):
        unrelated = result("Aesthetic Drawings by Julie", url="https://art.example.com/drawings")
        self.assertEqual(image_ranking.rank([unrelated], "git branch hallway visualization"), [])

    def test_missing_size_is_allowed(self):
        self.assertIsNone(image_ranking.rejection_reason({"title": "t", "image": "https://a.com/b.png"}))

    def test_plural_matches_singular(self):
        a = result("Hash tables explained")
        b = result("Linked lists explained")
        self.assertGreater(image_ranking.score(a, "hash table diagram"), image_ranking.score(b, "hash table diagram"))


class CachedPickTests(unittest.TestCase):
    """Cached downloads are re-checked: no metadata or an irrelevant title means re-fetch."""

    def test_cached_image_must_still_pass_ranking(self):
        import json
        import os
        import tempfile
        from PIL import Image
        from services.image_fetcher import ImageFetcher, _candidate_queries
        self.assertEqual(_candidate_queries("dns cache diagram", "How DNS works"),
                         ["dns cache diagram", "How DNS works diagram"])
        self.assertEqual(_candidate_queries("tcp handshake", ""), ["tcp handshake", "tcp handshake diagram"])
        with tempfile.TemporaryDirectory() as tmp:
            fetcher = ImageFetcher(cache_dir=tmp)
            path = os.path.join(tmp, "content_x.png")
            Image.new("RGB", (800, 500), "white").save(path)
            self.assertFalse(fetcher._cached_is_usable(path, "git branch diagram"))   # no metadata
            with open(path + ".json", "w", encoding="utf-8") as f:
                json.dump({"title": "Aesthetic Drawings", "url": "https://art.example.com", "image": ""}, f)
            self.assertFalse(fetcher._cached_is_usable(path, "git branch diagram"))   # irrelevant
            with open(path + ".json", "w", encoding="utf-8") as f:
                json.dump({"title": "Git branch diagram", "url": "https://git.example.com", "image": ""}, f)
            self.assertTrue(fetcher._cached_is_usable(path, "git branch diagram"))


class PerceptualHashTests(unittest.TestCase):

    def test_resized_copy_matches_and_different_picture_does_not(self):
        import os
        import tempfile
        from PIL import Image, ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (os.path.join(tmp, n) for n in ("a.png", "b.jpg", "c.png"))
            img = Image.new("RGB", (800, 500), "white")
            ImageDraw.Draw(img).rectangle([50, 50, 400, 300], fill="black")
            img.save(a)
            img.resize((400, 250)).save(b, quality=70)           # same picture, other size/format
            other = Image.new("RGB", (800, 500), "white")
            ImageDraw.Draw(other).ellipse([450, 200, 780, 480], fill="black")
            other.save(c)
            ha, hb, hc = (image_ranking.average_hash(p) for p in (a, b, c))
        self.assertLessEqual(image_ranking.hamming(ha, hb), 6)
        self.assertGreater(image_ranking.hamming(ha, hc), 6)


if __name__ == "__main__":
    unittest.main()
