# YOLO26s NEU-DET Technical Report

This report documents the checked-in `v4_yolo26s_neu_det` experiment from its model card, training configuration, metrics, and dataset-preparation code. It is a record of the experiment, not a claim that the run was reproduced in the current environment.

## Model and architecture provenance

The v4 detector is Ultralytics YOLO26s, initialized from the official COCO-pretrained `yolo26s.pt` checkpoint and fine-tuned for six-class object detection. The model card records 9.95 million parameters and 22.8 GFLOPs. The upstream [YOLO26 model reference](https://docs.ultralytics.com/models/yolo26/) describes the family-level design, including an optional end-to-end inference head, DFL-free box regression, and updated training components. The upstream [YOLO26 architecture YAML](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml) is the authoritative architecture definition; this repository does not vendor that YAML or record a layer-by-layer model summary.

The checked-in configuration identifies the pretrained initialization by the Ultralytics model name `yolo26s.pt`. The exact downloaded base-checkpoint SHA-256 and the Ultralytics version used for the historical v4 training run were not recorded and are therefore **unknown**. No other repository model weights were used to initialize v4. The current checked-in release weight `models/best_v4_yolo26s.pt` has SHA-256 `4af23e03d91dc48816b33439f994c0b1ff47dbb7d50ca4eb8d7b34bb165922fe`; this identifies the present repository artifact, not the original base checkpoint.

## Dataset and split

- **Source:** [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), downloaded by `scripts/prepare_neu_det.py` through KaggleHub unless a local source is supplied.
- **Images:** 1,800 grayscale images at 200 × 200 pixels, 300 per class; the repository describes 4,189 bounding boxes in the VOC annotations.
- **Classes, in numeric order:** `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- **Fixed split:** 1,260 train, 360 validation, 180 test. Per class, the 240 original training images are shuffled using seed 42; 30 are held out for test and 210 remain for training. The original 60-per-class validation split is retained. The test set contains 30 images per class and is not used to select the released seed.

The preparation script checks image/XML pairing, duplicate filename stems, and class names; converts Pascal VOC `(xmin, ymin, xmax, ymax)` boxes to normalized YOLO `(class, x_center, y_center, width, height)` labels; and writes `data/neu_yolo/data.yaml` with train, validation, and test splits. Coordinates are clamped to image bounds and invalid or empty annotations are rejected. The packaged annotation-audit README and the v4 model card report that the audit ZIP's 1,800 XML files are byte-identical to the source annotations; v4 therefore used the standard labels.

## Training methodology

The source configuration is [`configs/train/v4_yolo26s_neu_det.yaml`](../configs/train/v4_yolo26s_neu_det.yaml). It specifies:

| Setting | Value |
|---|---:|
| Initialization | `yolo26s.pt` (official Ultralytics COCO checkpoint) |
| Epoch limit / early stopping | 150 / patience 30 |
| Image size / batch | 640 / 32 |
| Seed / deterministic | 42 in the config; three experiment runs with seeds 0, 1, and 2 |
| Optimizer / schedule | `auto`, cosine learning-rate schedule, 3 warmup epochs |
| Workers / cache / AMP | 8 / RAM / enabled |
| Periodic checkpoint save | Every 10 epochs |
| HSV augmentation (`h`, `s`, `v`) | 0.0, 0.2, 0.3 |
| Geometry (`degrees`, `translate`, `scale`, `shear`) | 5.0, 0.1, 0.3, 1.0 |
| Mosaic / mixup / close mosaic | 1.0 / 0.05 / 15 epochs |
| Horizontal / vertical flip | 0.5 / 0.5 |

These settings are recorded in the YAML; they should not be confused with settings of the current YOLO26x template, which is an unbenchmarked starting point.

The model card says seeds 0, 1, and 2 were trained. Seed 1 was selected because its validation mAP50-95 was highest (0.394); selection was made on validation metrics, before using its held-out test results. The exact original shell command, runtime dependency versions, training-source revision, and base-checkpoint checksum were not captured in the archived run artifacts. The v4 model files and metrics were added in repository commit `da80dbd` on 2026-11-16; that commit is not evidence of the exact source revision used while training.

## Reproduction commands

The following commands use the checked-in fixed NEU-DET preparation and current trainer. Install a PyTorch/Torchvision pair appropriate for the host first; the exact historical runtime environment is unknown.

```bash
python -m pip install -r requirements-training.lock
python scripts/prepare_neu_det.py

# Train three independent seeds. The trainer registers each under a seed-suffixed version.
python scripts/train.py configs/train/v4_yolo26s_neu_det.yaml --seed 0
python scripts/train.py configs/train/v4_yolo26s_neu_det.yaml --seed 1
python scripts/train.py configs/train/v4_yolo26s_neu_det.yaml --seed 2

# Compare candidates on validation first; inspect the held-out test split only
# after fixing the selection rule/checkpoint.
python scripts/evaluate.py v4_yolo26s_neu_det_s0 --split val
python scripts/evaluate.py v4_yolo26s_neu_det_s1 --split val
python scripts/evaluate.py v4_yolo26s_neu_det_s2 --split val
python scripts/evaluate.py v4_yolo26s_neu_det_s1 --split test
```

The existing artifacts were not regenerated by these commands for this report.

## Results

### Released checkpoint: seed 1

Test metrics are from 180 held-out images and 416 instances:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| All | 0.790 | 0.716 | 0.779 | 0.440 |
| `crazing` | 0.689 | 0.329 | 0.466 | 0.167 |
| `inclusion` | 0.815 | 0.800 | 0.864 | 0.464 |
| `patches` | 0.862 | 0.838 | 0.882 | 0.543 |
| `pitted_surface` | 0.721 | 0.806 | 0.827 | 0.626 |
| `rolled-in_scale` | 0.718 | 0.628 | 0.670 | 0.318 |
| `scratches` | 0.933 | 0.893 | 0.967 | 0.522 |

Seed 1's validation mAP50-95 was 0.394. The model card reports approximately 3–4 ms/image inference at 640 pixels and 6–7 seconds/epoch on an NVIDIA RTX 3090; these are recorded hardware observations, not portable performance guarantees.

### Three-seed results

| Seed | Validation mAP50-95 | Test precision | Test recall | Test mAP50 | Test mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.390 | 0.699 | 0.683 | 0.727 | 0.410 |
| 1 (released) | 0.394 | 0.790 | 0.716 | 0.779 | 0.440 |
| 2 | 0.385 | 0.777 | 0.712 | 0.773 | 0.444 |
| Mean ± standard deviation | — | 0.755 ± 0.049 | 0.703 ± 0.018 | 0.760 ± 0.028 | 0.431 ± 0.018 |

The mean mAP50-95 is slightly above the recorded YOLO11n three-seed means (0.407 for the long-schedule control and 0.422 for Severstal fine-tuning), but the v4 seed range is 0.410–0.444. With only 180 test images, this does not establish a robust architecture-level improvement. `crazing` remains difficult (seed 1 recall 0.329), followed by `rolled-in_scale` (0.628). See the [model registry](../models/README.md) for the corresponding cross-version comparison.

## Future proprietary datasets and YOLO26x template

The shared trainer accepts a standard YOLO detection dataset YAML with `--data`. The YAML must name `train` and `val` image directories, may name `test`, and must define contiguous class names. Each image must have a matching label `.txt` under the corresponding `labels/` tree; use an empty file for a background image. The validator checks image/label pairing, orphan labels, numeric class IDs, and normalized bounding boxes before training. It returns split counts and a SHA-256 inventory fingerprint over the dataset YAML, relative image names/sizes, and label contents; image pixels and absolute paths are not included in that fingerprint.

Copy [`configs/datasets/yolo_dataset.template.yaml`](../configs/datasets/yolo_dataset.template.yaml) to a local YAML such as `configs/datasets/customer_a.yaml` (ignored by Git), edit its path and class names, and run:

```bash
python scripts/train.py configs/train/v5_yolo26x_template.yaml --data "C:/local/datasets/customer_a.yaml"
```

`--data` may be an absolute path or a path relative to the current working directory. Keep proprietary image and label data, credentials, and customer-specific YAML out of Git. Do not use this template to reinterpret the historical v4 NEU-DET results.

The x-model starter config exposes `device`, `batch`, `imgsz`, `workers`, `cache`, and `amp`; lower batch/image size and disable caching to fit available memory, or choose CPU/CUDA device explicitly. The current template uses batch 2, 640-pixel images, two workers, no cache, AMP, and automatic device selection. It is **not benchmarked**. Running it with `yolo26x.pt` may cause Ultralytics to download official pretrained weights; no weights were downloaded or added for this change.

## Run provenance and reproducibility limits

New trainer runs write `models/<version>/run_manifest.json` with the source Git revision and tracked-worktree dirty flag, configured model identity and file checksum when available, trained checkpoint checksum, seed, effective training arguments, Python/package versions, dataset split counts, YAML hash, and inventory fingerprint. Absolute paths, class names, and image pixels are deliberately omitted from the manifest.

[`requirements-training.lock`](../requirements-training.lock) pins direct training dependencies to versions present in, or available through, the current Python package index. It does not claim to reconstruct the historical v4 environment: its exact Ultralytics/Torch versions, complete transitive dependency lock, COCO base-weight checksum, and original training-source revision are unknown. PyTorch/Torchvision binaries must be matched to the user's platform and accelerator using the [official selector](https://pytorch.org/get-started/locally/).

In the current Python 3.11.9 environment, the checked-in NEU-DET data is not present. The Ultralytics package is not installed, and importing the installed Torch 2.15.0 fails because Windows Application Control blocks `torch_python.dll`. Therefore the new dataset validator tests can run on temporary fixtures, but a real YOLO26 model construction, NEU-DET split validation, and training smoke test could not be performed here. No alternate dataset was used for model verification, and no model weights were downloaded by this work.

## Implementation references

- Dataset split and VOC conversion: [`scripts/prepare_neu_det.py`](../scripts/prepare_neu_det.py)
- YOLO YAML/path and label validation: [`scripts/dataset_config.py`](../scripts/dataset_config.py)
- Training and provenance manifest: [`scripts/train.py`](../scripts/train.py)
- v4 training parameters: [`configs/train/v4_yolo26s_neu_det.yaml`](../configs/train/v4_yolo26s_neu_det.yaml)
- v4 seed 1 card and source metrics: [`models/v4_yolo26s_neu_det_s1/MODEL_CARD.md`](../models/v4_yolo26s_neu_det_s1/MODEL_CARD.md)
- Version comparison: [`models/README.md`](../models/README.md)
