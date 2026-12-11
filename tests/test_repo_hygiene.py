"""Guard: recordings of the actors, and anything derived from them, are never committed."""

import pathlib
import shutil
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Show recordings live in public/media/voices/originals/; reference clips or embeddings cut from them in private_refs/.
NEVER_TRACKED = ("public/", "private_refs/", "clones/")


def tracked_files():
    result = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


@unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "not a git checkout")
class RepoHygieneTests(unittest.TestCase):

    def test_no_recordings_or_their_derivatives_are_tracked(self):
        private = [path for path in tracked_files() if path.startswith(NEVER_TRACKED) or "/originals/" in path]
        self.assertEqual(private, [], "git rm --cached these: they are not ours to publish")

    def test_they_are_gitignored(self):
        ignored = subprocess.run(["git", "check-ignore", "public/media/voices/originals/michael.wav",
                                  "private_refs/michael/manifest.json"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(len(ignored.stdout.splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
