"""Train a model version from a config file and register it under models/<version>/.

Usage:
    python scripts/train.py configs/train/v1_yolo11n_baseline.yaml [--seed 0] [--skip-existing]

With --seed, the version is registered as <version>_s<seed>. An interrupted run
is resumed automatically from runs/<version>/weights/last.pt.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

if __package__:
    from .dataset_config import resolve_dataset_yaml, validate_dataset_yaml
else:
    from dataset_config import resolve_dataset_yaml, validate_dataset_yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_PACKAGES = (
    "ultralytics",
    "torch",
    "torchvision",
    "kagglehub",
    "PyYAML",
    "opencv-python",
    "matplotlib",
    "pandas",
    "numpy",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict:
    versions = {}
    for package in TRAINING_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def git_provenance() -> dict:
    revision = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip())
    return {"revision": revision, "worktree_dirty": dirty}


def checkpoint_identity(model, configured_source: str, fallback_path: Path | None = None) -> dict:
    candidates = []
    configured_path = Path(configured_source).expanduser()
    if not configured_path.is_absolute():
        configured_path = REPO_ROOT / configured_path
    candidates.extend((configured_path, fallback_path))
    resolved_checkpoint = getattr(model, "ckpt_path", None)
    if isinstance(resolved_checkpoint, (str, Path)) and str(resolved_checkpoint):
        candidates.append(Path(resolved_checkpoint))

    identity = {"configured_source": configured_source, "file_name": None, "sha256": None}
    for candidate in candidates:
        if candidate and candidate.is_file():
            identity["file_name"] = candidate.name
            identity["sha256"] = file_sha256(candidate)
            break
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--data",
        help="Override the config dataset YAML; relative paths are resolved from the current directory",
    )
    parser.add_argument("--seed", type=int, help="Override the config seed and suffix the version")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing model version")
    parser.add_argument("--skip-existing", action="store_true", help="Exit quietly if the version exists")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit(f"Training config must contain a YAML mapping: {config_path}")
    if not all(key in config for key in ("version", "model", "data")):
        raise SystemExit(f"Training config must define version, model, and data: {config_path}")
    if not isinstance(config.get("train", {}), dict):
        raise SystemExit(f"Training config 'train' must be a mapping: {config_path}")
    train_args = dict(config.get("train", {}))
    version = config["version"]
    if args.seed is not None:
        version = f"{version}_s{args.seed}"
        train_args["seed"] = args.seed

    model_dir = REPO_ROOT / "models" / version
    run_dir = REPO_ROOT / "runs" / version

    if (model_dir / "weights" / "best.pt").exists() and not args.force:
        if args.skip_existing:
            print(f"{version} already trained, skipping.")
            return
        raise SystemExit(f"{model_dir} already has weights. Use a new version name or --force.")

    data_value = args.data or config["data"]
    data_base = Path.cwd() if args.data else REPO_ROOT
    data_yaml = resolve_dataset_yaml(data_value, data_base)
    dataset_summary = validate_dataset_yaml(data_yaml, data_yaml.parent)

    last_weights = run_dir / "weights" / "last.pt"
    model_source = str(config["model"])
    checkpoint_path = None
    if last_weights.exists() and not args.force:
        print(f"Resuming {version} from {last_weights}")
        checkpoint_path = last_weights
        model = YOLO(str(last_weights))
        model.train(resume=True)
    else:
        # Local checkpoint paths are resolved against the repo; anything else is an Ultralytics model name
        local_model_source = Path(model_source).expanduser()
        if not local_model_source.is_absolute():
            local_model_source = REPO_ROOT / local_model_source
        if local_model_source.is_file():
            checkpoint_path = local_model_source
            model = YOLO(str(local_model_source))
        else:
            model = YOLO(model_source)

        train_args.setdefault("device", 0 if torch.cuda.is_available() else "cpu")
        model.train(
            data=str(data_yaml),
            project=str(REPO_ROOT / "runs"),
            name=version,
            exist_ok=True,
            plots=True,
            **train_args,
        )

    (model_dir / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", model_dir / "weights" / "best.pt")
    registered_config = {**config, "version": version, "train": train_args}
    if args.data:
        registered_config["data"] = "<external dataset YAML; supply --data>"
    (model_dir / "train_config.yaml").write_text(
        yaml.safe_dump(registered_config, sort_keys=False),
        encoding="utf-8",
    )
    if (run_dir / "results.csv").exists():
        (model_dir / "metrics").mkdir(exist_ok=True)
        shutil.copy2(run_dir / "results.csv", model_dir / "metrics" / "train_results.csv")

    manifest = {
        "python_version": sys.version.split()[0],
        "version": version,
        "source": git_provenance(),
        "model": checkpoint_identity(model, model_source, checkpoint_path),
        "trained_checkpoint": {
            "file_name": "best.pt",
            "sha256": file_sha256(model_dir / "weights" / "best.pt"),
        },
        "dataset": dataset_summary,
        "seed": train_args.get("seed"),
        "training_config_sha256": file_sha256(config_path),
        "training_config": train_args,
        "dependencies": package_versions(),
    }
    (model_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Registered {version} at {model_dir}")
    print(f"Next: python scripts/evaluate.py {version}")


if __name__ == "__main__":
    main()
