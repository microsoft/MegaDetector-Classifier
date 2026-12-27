# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import supervision as sv
from PIL import Image

from src.utils.utils import save_crop_images


class CropPathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "cropped_resized"
        self.source = self.root / "cat.png"
        Image.new("RGB", (8, 6), (10, 20, 30)).save(self.source)
        self.result = {
            "img_id": self.source.as_posix(),
            "detections": sv.Detections(
                xyxy=np.array([[1, 1, 5, 4]]), class_id=np.array([0])
            ),
        }

    def save(self, rows, name="train_annotations.csv"):
        csv_path = self.root / name
        pd.DataFrame(rows, columns=["path", "classification", "label"]).to_csv(
            csv_path, index=False
        )
        return Path(save_crop_images(
            [self.result], str(self.output), csv_path.as_posix()
        ))

    def test_forward_slash_annotation(self):
        self.check_crop("imgs/cat.png")

    def test_backslash_annotation(self):
        self.check_crop(r"imgs\cat.png")

    def check_crop(self, path):
        csv_path = self.save([(path, 23, "cat")])
        self.assertEqual(csv_path, self.output / "train_annotations_cropped.csv")
        rows = pd.read_csv(csv_path)
        self.assertEqual(rows.values.tolist(), [["0_0_cat.png", 23, "cat"]])
        with Image.open(self.output / rows.at[0, "path"]) as crop:
            self.assertEqual(crop.size, (4, 3))
            self.assertEqual(crop.getpixel((0, 0)), (10, 20, 30))

    def test_longer_filename_suffix_does_not_supply_the_label(self):
        csv_path = self.save([("bobcat.png", 71, "bobcat"), ("cat.png", 23, "cat")])
        self.assertEqual(pd.read_csv(csv_path).values.tolist(), [["0_0_cat.png", 23, "cat"]])

    def test_annotation_name_keeps_dots_in_stem(self):
        csv_path = self.save([("cat.png", 23, "cat")], "train.v1.csv")
        self.assertEqual(csv_path, self.output / "train.v1_cropped.csv")

    def test_conflicting_labels_for_one_flat_filename_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "cat.png"):
            self.save([("cat.png", 23, "cat"), ("imgs/cat.png", 71, "bobcat")])
