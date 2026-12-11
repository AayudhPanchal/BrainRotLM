"""Characters animated from a finished picture."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from config.avatars import AVATARS, Avatar, Spot, avatar_of
from config.characters import CHARACTERS
from services import avatars
from services.character_rig import CANVAS_H, CANVAS_W, MOUTH_SHAPES, Pose, render_pose
from services.figures import draw_character
from services.lipsync import Lips

SKIN, SHIRT, LIPS = (230, 190, 160, 255), (40, 60, 120, 255), (150, 30, 30, 255)
FACE = Avatar(mouth=Spot((250, 220), 30, 14), mouth_width=44, eyes=(Spot((225, 160), 14, 7), Spot((275, 160), 14, 7)),
              neck=(250, 270), chin_y=260, shoulder_y=300)


def _picture() -> Image.Image:
    picture = Image.new("RGBA", (500, 500), (0, 0, 0, 0))
    pen = ImageDraw.Draw(picture)
    pen.rectangle([100, 290, 400, 500], fill=SHIRT)
    pen.ellipse([180, 80, 320, 300], fill=SKIN)
    pen.ellipse([225, 212, 275, 228], fill=LIPS)
    for x in (225, 275):
        pen.ellipse([x - 8, 155, x + 8, 165], fill=(0, 0, 0, 255))
    return picture


class AvatarTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        _picture().save(os.path.join(folder.name, "jim.png"))
        for patch in (mock.patch("config.avatars.AVATAR_DIR", folder.name), mock.patch.dict(AVATARS, jim=FACE)):
            patch.start()
            self.addCleanup(patch.stop)
        self._forget_drawings()
        self.addCleanup(self._forget_drawings)

    @staticmethod
    def _forget_drawings():
        for cached in (avatars._draw_cached, avatars._with_face, avatars._without_mouth):
            cached.cache_clear()

    def test_the_picture_replaces_the_drawn_look(self):
        image = draw_character("jim", Pose())
        self.assertEqual(image.size, (CANVAS_W, CANVAS_H))
        self.assertNotEqual(image.tobytes(), render_pose("jim", Pose()).tobytes())

    def test_a_missing_picture_falls_back_to_the_drawn_look(self):
        self.assertIsNone(avatar_of("pam"))
        self.assertEqual(draw_character("pam", Pose()).tobytes(), render_pose("pam", Pose()).tobytes())

    def test_the_original_mouth_is_painted_out(self):
        lips = np.array(LIPS[:3])
        picture, _ = avatars._without_mouth("jim")
        cleaned = np.asarray(picture)[200:240, 210:290, :3]
        self.assertFalse((cleaned == lips).all(axis=-1).any())

    def test_mouths_moods_and_blinks_change_the_face(self):
        mouths = {draw_character("jim", Pose(mouth=shape)).tobytes() for shape in MOUTH_SHAPES}
        self.assertEqual(len(mouths), len(MOUTH_SHAPES))
        poses = (Pose(), Pose("annoyed"), Pose("excited"), Pose(blinking=True))
        self.assertEqual(len({draw_character("jim", pose).tobytes() for pose in poses}), len(poses))

    def test_the_jaw_drops_as_the_mouth_opens(self):
        shut, wide = (np.asarray(draw_character("jim", Pose(smooth_lips=Lips(open=amount)))).astype(int) for amount in (0, 1))
        forehead, chin = slice(150, 280), slice(440, 500)
        self.assertLessEqual(np.abs(shut[forehead] - wide[forehead]).max(), 2)
        self.assertGreater(np.abs(shut[chin] - wide[chin]).max(), 50)

    def test_head_motion_leaves_the_body_still(self):
        still = np.asarray(draw_character("jim", Pose()))
        moved = np.asarray(draw_character("jim", Pose(head_tilt=8, head_drop=8)))
        chest = slice(CANVAS_H - 150, CANVAS_H)
        self.assertLessEqual(np.abs(still[chest].astype(int) - moved[chest]).max(), 2)
        self.assertGreater(np.abs(still[:400].astype(int) - moved[:400]).max(), 50)

    def test_mirroring_flips_the_picture(self):
        pose = Pose(mouth="wide")
        self.assertTrue(np.array_equal(np.asarray(draw_character("jim", pose))[:, ::-1],
                                       np.asarray(draw_character("jim", pose, mirrored=True))))


class AvatarListTests(unittest.TestCase):

    def test_avatars_belong_to_real_characters(self):
        self.assertTrue(set(AVATARS) <= set(CHARACTERS))


if __name__ == "__main__":
    unittest.main()
