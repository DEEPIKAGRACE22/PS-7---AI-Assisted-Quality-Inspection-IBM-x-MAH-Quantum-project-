"""Validation helpers for standard YOLO detection dataset YAML files."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def resolve_dataset_yaml(value: str | Path, base_dir: Path) -> Path:
    """Resolve a dataset YAML path, allowing absolute paths outside the repository."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Dataset YAML does not exist: {path}")
    return path


def _class_names(data: dict) -> list[str]:
    names = data.get("names")
    if isinstance(names, dict):
        parsed = {}
        for key, value in names.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError("Dataset 'names' mapping must use contiguous integer IDs") from exc
            parsed[class_id] = value
        if sorted(parsed) != list(range(len(parsed))):
            raise ValueError("Dataset 'names' mapping must use contiguous integer IDs starting at 0")
        names = [parsed[i] for i in range(len(parsed))]
    if not isinstance(names, list) or not names:
        raise ValueError("Dataset YAML must define a non-empty 'names' list or mapping")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Every dataset class name must be a non-empty string")
    if len(set(names)) != len(names):
        raise ValueError("Dataset class names must be unique")
    if "nc" in data and data["nc"] != len(names):
        raise ValueError(f"Dataset 'nc' is {data['nc']}, but 'names' defines {len(names)} classes")
    return names


def _label_directory(image_directory: Path) -> Path:
    parts = list(image_directory.parts)
    image_indices = [i for i, part in enumerate(parts) if part.lower() == "images"]
    if not image_indices:
        raise ValueError(
            f"YOLO image split path must contain an 'images' directory: {image_directory}"
        )
    parts[image_indices[-1]] = "labels"
    return Path(*parts)


def _validate_label(label_path: Path, class_count: int) -> int:
    instances = 0
    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected class and four normalized box values")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number}: label values must be numeric") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{label_path}:{line_number}: label values must be finite")
        class_id = values[0]
        if not class_id.is_integer() or not 0 <= int(class_id) < class_count:
            raise ValueError(f"{label_path}:{line_number}: class ID is outside the configured names")
        x_center, y_center, width, height = values[1:]
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label_path}:{line_number}: box values must be normalized to [0, 1]")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            raise ValueError(f"{label_path}:{line_number}: box extends outside image width")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            raise ValueError(f"{label_path}:{line_number}: box extends outside image height")
        instances += 1
    return instances


def validate_dataset_yaml(value: str | Path, base_dir: Path) -> dict:
    """Validate directory-based YOLO splits and return a non-sensitive run summary.

    Every image must have a matching label file; an empty label file represents a
    background image. The returned fingerprint hashes the YAML, relative file
    names, image sizes, and label contents, but not image pixels or absolute paths.
    """
    yaml_path = resolve_dataset_yaml(value, base_dir)
    raw_yaml = yaml_path.read_bytes()
    try:
        data = yaml.safe_load(raw_yaml) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid dataset YAML: {yaml_path}") from exc
    if not isinstance(data, dict):
        raise ValueError("Dataset YAML must contain a mapping")

    names = _class_names(data)
    dataset_root_value = data.get("path", ".")
    if not isinstance(dataset_root_value, str):
        raise ValueError("Dataset YAML 'path' must be a string")
    dataset_root = Path(dataset_root_value).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = yaml_path.parent / dataset_root
    dataset_root = dataset_root.resolve()

    fingerprint = hashlib.sha256()
    fingerprint.update(hashlib.sha256(raw_yaml).hexdigest().encode("ascii"))
    split_summary = {}
    for split in ("train", "val", "test"):
        configured = data.get(split)
        if configured is None:
            if split in ("train", "val"):
                raise ValueError(f"Dataset YAML must define the '{split}' split")
            continue
        split_paths = configured if isinstance(configured, list) else [configured]
        if not split_paths or any(not isinstance(item, str) for item in split_paths):
            raise ValueError(f"Dataset '{split}' split must be a directory path or list of paths")

        image_paths = []
        label_directories = set()
        for configured_path in split_paths:
            image_directory = Path(configured_path).expanduser()
            if not image_directory.is_absolute():
                image_directory = dataset_root / image_directory
            image_directory = image_directory.resolve()
            if not image_directory.is_dir():
                raise ValueError(f"Dataset '{split}' image directory does not exist: {image_directory}")
            label_directories.add(_label_directory(image_directory))
            image_paths.extend(
                path for path in image_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        image_paths.sort()
        if not image_paths:
            raise ValueError(f"Dataset '{split}' split contains no supported images")

        seen_labels = set()
        instance_count = 0
        for image_path in image_paths:
            image_directories = [
                parent for parent in image_path.parents
                if parent.name.lower() == "images"
            ]
            if not image_directories:
                raise ValueError(f"YOLO image path must be under an 'images' directory: {image_path}")
            label_directory = _label_directory(image_path.parent)
            relative_image = image_path.relative_to(image_directories[-1])
            label_path = label_directory / image_path.with_suffix(".txt").name
            if not label_path.is_file():
                raise ValueError(f"Missing YOLO label file for image: {image_path}")
            if label_path in seen_labels:
                raise ValueError(f"Multiple images map to the same YOLO label: {label_path}")
            seen_labels.add(label_path)
            instance_count += _validate_label(label_path, len(names))
            label_bytes = label_path.read_bytes()
            label_digest = hashlib.sha256(label_bytes).hexdigest()
            fingerprint.update(
                f"{split}\0{relative_image.as_posix()}\0{image_path.stat().st_size}\0{label_digest}\n"
                .encode("utf-8")
            )

        for label_directory in label_directories:
            for label_path in label_directory.rglob("*.txt"):
                if label_path not in seen_labels:
                    raise ValueError(f"YOLO label has no matching image: {label_path}")

        split_summary[split] = {
            "images": len(image_paths),
            "instances": instance_count,
        }

    return {
        "config_sha256": hashlib.sha256(raw_yaml).hexdigest(),
        "fingerprint": fingerprint.hexdigest(),
        "fingerprint_method": "dataset YAML + relative image names/sizes + label contents; image pixels excluded",
        "class_count": len(names),
        "splits": split_summary,
    }
