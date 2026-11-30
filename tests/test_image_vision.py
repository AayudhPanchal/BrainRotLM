"""CLIP picture check: diagrams pass, non-figures fail, missing model degrades gracefully."""

import os
import tempfile
import unittest

from PIL import Image, ImageDraw

from services.image_vision import ImageVerifier

AVATAR = "public/media/avatars/or_dwight.png"


def diagram(path):
    """A simple boxes-and-arrows flowchart."""
    img = Image.new("RGB", (900, 500), "white")
    d = ImageDraw.Draw(img)
    for i, label in enumerate(["Client", "Resolver", "Root", "Server"]):
        x = 40 + i * 220
        d.rectangle([x, 200, x + 160, 280], outline="black", width=4)
        d.text((x + 40, 230), label, fill="black")
        if i < 3:
            d.line([x + 160, 240, x + 220, 240], fill="black", width=4)
            d.polygon([(x + 220, 240), (x + 205, 232), (x + 205, 248)], fill="black")
    img.save(path)


class ImageVerifierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.verifier = ImageVerifier(device="cpu")
        if not cls.verifier._load():
            raise unittest.SkipTest("CLIP weights not in the local Hugging Face cache")

    def test_diagram_accepted_and_portrait_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "flow.png")
            diagram(path)
            self.assertTrue(self.verifier.accepts(path, "DNS resolution"))
        self.assertFalse(self.verifier.accepts(AVATAR, "DNS resolution"))


class MissingModelTests(unittest.TestCase):

    def test_unavailable_model_never_blocks_a_render(self):
        verifier = ImageVerifier()
        verifier.available = False
        self.assertIsNone(verifier.concept_probability(AVATAR, "anything"))
        self.assertTrue(verifier.accepts(AVATAR, "anything"))


if __name__ == "__main__":
    unittest.main()
