from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


REPO = Path(__file__).resolve().parents[1]


class SpaceSyncTests(unittest.TestCase):
    def test_sync_preserves_hosted_app_and_copies_current_backend(self):
        with TemporaryDirectory() as directory:
            space = Path(directory)
            hosted_files = {
                "README.md": "sdk: streamlit\n",
                "app.py": "import streamlit\n",
                "requirements.txt": "streamlit\n",
            }
            for filename, content in hosted_files.items():
                (space / filename).write_text(content)
            (space / "retrieval").mkdir()
            (space / "retrieval/router.py").write_text("# stale router\n")

            subprocess.run(["bash", str(REPO / "scripts/sync-space.sh"), str(space)], check=True)

            for filename, content in hosted_files.items():
                self.assertEqual((space / filename).read_text(), content)
            self.assertEqual(
                (space / "retrieval/router.py").read_bytes(),
                (REPO / "retrieval/router.py").read_bytes(),
            )
            self.assertFalse((space / "retrieval/retrieval").exists())

            corpus = (REPO / "data/processed/documents.json").read_bytes()
            self.assertEqual((space / "documents.json").read_bytes(), corpus)
            self.assertEqual((space / "data/processed/documents.json").read_bytes(), corpus)

    def test_sync_rejects_a_checkout_without_the_hosted_app(self):
        with TemporaryDirectory() as directory:
            space = Path(directory)
            (space / "README.md").touch()
            result = subprocess.run(
                ["bash", str(REPO / "scripts/sync-space.sh"), str(space)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing Space file: app.py", result.stderr)
            self.assertFalse((space / "retrieval").exists())
