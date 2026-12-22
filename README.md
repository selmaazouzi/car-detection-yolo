# Vision research toolkit

This repository is a starting point for computer-vision experiments. The current codebase contains tools for object detection, dataset preparation, motion-attribute estimation, and inference. These components reflect the inherited baseline and can be replaced or removed as the research question is defined.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/scripts/` | Calibration, dataset preparation, annotation and utility scripts |
| `src/inferences/` | Image inference and shared inference helpers |
| `src/tests_unitaires/` | Existing unit tests |

Some workflows additionally expect local datasets, model weights, ROS 2 packages, or CUDA. Those resources are not guaranteed to be present in a fresh checkout.

## Setup

The main Poetry configuration targets Python 3.10. Create an environment and install the declared dependencies:

```bash
poetry install
```

ROS 2 workflows have additional platform-specific requirements and are not covered by the base installation.

## Main entry points

- Train YOLO models: `poetry run python train_yolo.py`
- Train the yaw/speed/distance model: `poetry run python train_yaw_speed_distance.py`
- Prepare a dataset split: `poetry run python src/scripts/split_dataset.py`
- Generate annotations from simulator ground truth: `poetry run python src/scripts/creation_dataset_gt.py`

The repository does not include dataset files, dataset YAML configurations, or pretrained YOLO weights. Add your own data configuration and model weights locally before running training or inference. Check each script's paths, camera calibration, and tracking settings first.

## Research-specific configuration

Before adapting the baseline, identify the new study's research question, data sources, target labels, evaluation protocol, and deployment constraints. Then add the dataset configuration and update the scripts and project metadata accordingly. Do not commit raw data, credentials, or machine-specific paths.
