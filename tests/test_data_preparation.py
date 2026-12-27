"""Regression: official test annotations must never enter training preparation."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from signsense.common import read_json
from signsense.data import prepare_gtsrb


class PreparationTests(unittest.TestCase):
    def test_test_annotations_excluded_and_official_test_kept_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "raw/gtsrb"
            header = ["Filename", "Width", "Height", "ROI.x1", "ROI.y1", "ROI.x2", "ROI.y2", "ClassId"]
            for cls in range(43):
                directory = raw / "GTSRB/Final_Training/Images" / f"{cls:05d}"
                directory.mkdir(parents=True)
                with (directory / f"GT-{cls:05d}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream, delimiter=";")
                    writer.writerow(header)
                    for track in range(2):
                        name = f"{track:05d}_00000.ppm"
                        Image.new("RGB", (12, 10), "red").save(directory / name)
                        writer.writerow([name, 12, 10, 0, 0, 11, 9, cls])
            test_dir = raw / "GTSRB/Final_Test/Images"
            test_dir.mkdir(parents=True)
            # Labeled test GT is at the raw root; unlabeled GT is with the test images.
            with (raw / "GT-final_test.csv").open("w", newline="") as labeled, (test_dir / "GT-final_test.csv").open("w", newline="") as unlabeled:
                labeled_writer, unlabeled_writer = csv.writer(labeled, delimiter=";"), csv.writer(unlabeled, delimiter=";")
                labeled_writer.writerow(header)
                unlabeled_writer.writerow(header[:-1])
                for index, cls in enumerate((14, 17)):
                    name = f"{index:05d}.ppm"
                    Image.new("RGB", (12, 10), "blue").save(test_dir / name)
                    row = [name, 12, 10, 0, 0, 11, 9, cls]
                    labeled_writer.writerow(row)
                    unlabeled_writer.writerow(row[:-1])
            with patch.dict("signsense.data.EXPECTED_GTSRB_COUNTS", {"train": 86, "test": 2}):
                counts = prepare_gtsrb(root, 42)
            self.assertEqual(counts, {"train": 43, "val": 43, "test": 2})
            manifest = read_json(root / "processed/gtsrb.json")
            development = manifest["train"] + manifest["val"]
            self.assertTrue(all("Final_Training" in r["path"] for r in development))
            self.assertTrue(all("Final_Test" in r["path"] for r in manifest["test"]))
            self.assertEqual([r["label"] for r in manifest["test"]], [14, 17])
            self.assertEqual(read_json(root / "processed/gtsrb_integrity.json")["issues"], [])


if __name__ == "__main__":
    unittest.main()
