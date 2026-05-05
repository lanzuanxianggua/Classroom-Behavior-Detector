# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Classroom Behavior Detector is a YOLO-based object detection project for recognizing student behaviors in classroom images. It currently contains only datasets and pretrained model weights — no source code, tests, or build system exists yet.

## Dataset

Two YOLO-format datasets are present:

| Directory | Train Images | Val Images | Notes |
|-----------|-------------|-----------|-------|
| `Data/` | 5,193 | 1,671 | Primary dataset, `Data/data.yaml` config |
| `datasets/` | 3,418 | 848 | Secondary/expanded dataset |

**Classes (3):** `hand-raising` (0), `read` (1), `write` (2)

Label format is standard YOLO: `class_id center_x center_y width height` (normalized coordinates).

**Path issue:** `Data/data.yaml` contains hardcoded absolute paths from a different machine (`C:\Users\17608\Desktop\yolo-vue-project\...`). These must be updated to match the local environment before training. Use relative paths when generating new configs.

## Model

- `yolo11n.pt` — YOLOv11 nano pretrained weights (Ultralytics), used as a base for fine-tuning or direct inference.

## Typical Workflow

This project uses the Ultralytics YOLO framework. To train:

```bash
pip install ultralytics
yolo train model=yolo11n.pt data=Data/data.yaml epochs=100 imgsz=640
```

To run inference:

```bash
yolo predict model=runs/detect/train/weights/best.pt source=path/to/image.jpg
```

## Large Files

The dataset directories and zip archives are multiple GB each. Avoid globbing or reading contents of `Data/images/`, `datasets/images/`, or the `.zip` files. The `.cache` files in label directories are Ultralytics cache artifacts and can be regenerated.
