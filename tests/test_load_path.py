import tempfile
import unittest
from pathlib import Path

from humanoid.utils.helpers import get_load_path


class LoadPathTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / "2025-02-02"
        self.run.mkdir()
        for name in ("model_9.pt", "model_10.pt", "model_10.pt.bak"):
            (self.run / name).touch()
        (self.run / "model_99.pt").mkdir()

    def test_last_run(self):
        (self.root / "exported").mkdir()
        (self.root / "notes.txt").touch()
        for run in (-1, "-1"):
            with self.subTest(run=run):
                self.assertEqual(get_load_path(str(self.root), run), str(self.run / "model_10.pt"))

    def test_named_run(self):
        self.assertEqual(get_load_path(self.root, self.run.name), str(self.run / "model_10.pt"))
        self.assertEqual(get_load_path(self.root, self.run.name, 9), str(self.run / "model_9.pt"))

    def test_missing_checkpoints(self):
        (self.root / "empty").mkdir()
        with self.assertRaisesRegex(ValueError, "empty"):
            get_load_path(self.root, "empty")
