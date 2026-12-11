"""CLIP picture check: diagrams pass, non-figures fail, missing model degrades gracefully."""

import os
import tempfile
import unittest

from PIL import Image, ImageDraw

from services.image_vision import ImageVerifier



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


def cartoon_character(path):
    """A drawn character: a picture, not an explanatory figure."""
    from services.character_rig import Pose, render_pose

    canvas = Image.new("RGB", (560, 720), (90, 120, 160))
    canvas.paste(render_pose("rex", Pose("excited", "wide", gesture="raise")), mask=None)
    canvas.save(path)


class ImageVerifierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.verifier = ImageVerifier(device="cpu")
        if not cls.verifier._load():
            raise unittest.SkipTest("CLIP weights not in the local Hugging Face cache")

    def test_diagram_accepted_and_cartoon_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow, cartoon = os.path.join(tmp, "flow.png"), os.path.join(tmp, "cartoon.png")
            diagram(flow)
            cartoon_character(cartoon)
            self.assertTrue(self.verifier.accepts(flow, "DNS resolution"))
            self.assertFalse(self.verifier.accepts(cartoon, "DNS resolution"))


class MissingModelTests(unittest.TestCase):

    def test_unavailable_model_never_blocks_a_render(self):
        verifier = ImageVerifier()
        verifier.available = False
        with tempfile.TemporaryDirectory() as tmp:
            cartoon = os.path.join(tmp, "cartoon.png")
            cartoon_character(cartoon)
            self.assertIsNone(verifier.concept_probability(cartoon, "anything"))
            self.assertTrue(verifier.accepts(cartoon, "anything"))


if __name__ == "__main__":
    unittest.main()
