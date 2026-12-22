# Vision research toolkit

This repository is a starting point for computer-vision experiments. The current codebase contains tools for object detection, dataset preparation, motion-attribute estimation, inference, and optional ROS 2 / RTMaps integration. These components reflect the inherited baseline and can be replaced or removed as the research question is defined.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/scripts/` | Calibration, dataset preparation, annotation and utility scripts |
| `src/inferences/` | Image inference and shared inference helpers |
| `src/rtmdet_configs/` | RTMDet configuration files |
| `src/rtmaps_detection/` | RTMaps integration and inference components |
| `src/tools/app_streamlit/` | Streamlit annotation and prediction interfaces |
| `src/tests_unitaires/` | Existing unit tests |
| `datasets/`, `models/` | Dataset configuration and model assets |
| `docs/` | Sphinx documentation |

Some workflows additionally expect local datasets, model weights, ROS 2 packages, RTMaps, CUDA, or external MMDetection installations. Those resources are not guaranteed to be present in a fresh checkout.

## Setup

The main Poetry configuration targets Python 3.10. Create an environment and install the declared dependencies:

```bash
poetry install
```

For Python 3.11, `pyproject_311.toml` is provided as an alternate configuration; use it only if that environment is needed. ROS 2, RTMaps, and RTMDet workflows have additional platform-specific requirements and are not covered by the base installation.

## Main entry points

- Train YOLO models: `poetry run python train_yolo.py`
- Train the yaw/speed/distance model: `poetry run python train_yaw_speed_distance.py`
- Prepare a dataset split: `poetry run python src/scripts/split_dataset.py`
- Generate annotations from simulator ground truth: `poetry run python src/scripts/creation_dataset_gt.py`
- Launch the Streamlit interfaces: `./src/tools/app_streamlit/run_streamlit.sh`

Check each script's configuration before running it. Data paths, model weights, camera calibration, and tracking settings are project-specific and should be supplied for the new study rather than assumed from the inherited defaults.

## Documentation

Build the Sphinx documentation with:

```bash
poetry run sphinx-build -b html docs docs/_build/html
```

## Research-specific configuration

Before adapting the baseline, identify the new study's research question, data sources, target labels, evaluation protocol, and deployment constraints. Then update the dataset definitions, model configuration, scripts, documentation, and project metadata accordingly. Do not commit raw data, credentials, or machine-specific paths.
