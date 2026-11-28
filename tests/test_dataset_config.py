import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.dataset_config import resolve_dataset_yaml, validate_dataset_yaml
from scripts.train import checkpoint_identity


def write_dataset(root: Path) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / "sample.jpg").write_bytes(b"fixture image")
        (root / "labels" / split / "sample.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )
    config = root / "dataset.yaml"
    config.write_text(
        yaml.safe_dump({
            "path": str(root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": ["surface-defect"],
            "nc": 1,
        }),
        encoding="utf-8",
    )
    return config


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def test_validate_standard_yolo_splits_and_summary(self):
        config = write_dataset(self.root)
        summary = validate_dataset_yaml(config, self.root)

        self.assertEqual(summary["class_count"], 1)
        self.assertEqual(summary["splits"], {
            "train": {"images": 1, "instances": 1},
            "val": {"images": 1, "instances": 1},
            "test": {"images": 1, "instances": 1},
        })
        self.assertEqual(len(summary["config_sha256"]), 64)
        self.assertEqual(len(summary["fingerprint"]), 64)

    def test_absolute_dataset_yaml_can_live_outside_base_directory(self):
        config = write_dataset(self.root / "external")

        self.assertEqual(resolve_dataset_yaml(config, self.root / "repo"), config.resolve())
        summary = validate_dataset_yaml(config, self.root / "repo")
        self.assertEqual(summary["splits"]["train"]["images"], 1)

    def test_missing_image_label_pair_is_rejected(self):
        config = write_dataset(self.root)
        (self.root / "labels" / "val" / "sample.txt").unlink()

        with self.assertRaisesRegex(ValueError, "Missing YOLO label"):
            validate_dataset_yaml(config, self.root)

    def test_orphan_label_is_rejected(self):
        config = write_dataset(self.root)
        (self.root / "labels" / "train" / "orphan.txt").write_text("", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "no matching image"):
            validate_dataset_yaml(config, self.root)

    def test_non_contiguous_class_names_are_rejected(self):
        config = write_dataset(self.root)
        dataset = yaml.safe_load(config.read_text(encoding="utf-8"))
        dataset["names"] = {0: "surface-a", 2: "surface-b"}
        dataset["nc"] = 2
        config.write_text(yaml.safe_dump(dataset), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "contiguous integer IDs"):
            validate_dataset_yaml(config, self.root)

    def test_validation_split_is_required(self):
        config = write_dataset(self.root)
        dataset = yaml.safe_load(config.read_text(encoding="utf-8"))
        del dataset["val"]
        config.write_text(yaml.safe_dump(dataset), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must define the 'val' split"):
            validate_dataset_yaml(config, self.root)

    def test_invalid_labels_are_rejected(self):
        for index, label in enumerate((
            "1 0.5 0.5 0.2 0.2\n",
            "0 0.5 0.5 1.2 0.2\n",
            "0 0.5 0.5 0.2\n",
        )):
            with self.subTest(label=label):
                case_root = self.root / str(index)
                config = write_dataset(case_root)
                (case_root / "labels" / "train" / "sample.txt").write_text(
                    label, encoding="utf-8"
                )

                with self.assertRaises(ValueError):
                    validate_dataset_yaml(config, case_root)

    def test_empty_label_file_is_valid_for_background_image(self):
        config = write_dataset(self.root)
        (self.root / "labels" / "train" / "sample.txt").write_text("", encoding="utf-8")

        summary = validate_dataset_yaml(config, self.root)

        self.assertEqual(summary["splits"]["train"]["instances"], 0)

    def test_local_checkpoint_identity_includes_sha256(self):
        checkpoint = self.root / "weights.pt"
        checkpoint.write_bytes(b"checkpoint fixture")

        identity = checkpoint_identity(SimpleNamespace(ckpt_path=None), str(checkpoint))

        self.assertEqual(identity["file_name"], "weights.pt")
        self.assertEqual(len(identity["sha256"]), 64)

    def test_yolo26x_template_declares_supported_resource_controls(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "train" / "v5_yolo26x_template.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        self.assertEqual(config["model"], "yolo26x.pt")
        self.assertTrue({"device", "batch", "imgsz", "workers", "cache", "amp"} <= config["train"].keys())


if __name__ == "__main__":
    unittest.main()

