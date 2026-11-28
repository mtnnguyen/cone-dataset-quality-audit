import tempfile
import unittest
from pathlib import Path
from audit_exact_duplicates import audit

class ExactAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for split in ("train", "valid", "test"):
            (self.root / split / "images").mkdir(parents=True)

    def put(self, split, name, data):
        (self.root / split / "images" / name).write_bytes(data)

    def test_renamed_cross_split_copy(self):
        self.put("train", "a.jpg", b"same")
        self.put("test", "b.png", b"same")
        result = audit(self.root)
        self.assertEqual(len(result["cross_split_groups"]), 1)
        self.assertEqual(result["image_counts"]["test"], 1)

    def test_same_split_only(self):
        self.put("train", "a.jpg", b"same")
        self.put("train", "b.jpg", b"same")
        self.assertEqual(audit(self.root)["cross_split_groups"], [])

    def test_same_name_different_bytes(self):
        self.put("train", "a.jpg", b"one")
        self.put("valid", "a.jpg", b"two")
        self.assertEqual(audit(self.root)["cross_split_groups"], [])

    def test_missing_split(self):
        (self.root / "test" / "images").rmdir()
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_empty_and_nonimage(self):
        self.put("train", "notes.txt", b"ignored")
        self.assertEqual(audit(self.root)["image_counts"], {"train": 0, "valid": 0, "test": 0})
