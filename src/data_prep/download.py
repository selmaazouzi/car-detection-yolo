"""Download the pinned public vehicle-detection dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

REPOSITORY_ID = "LibreYOLO/vehicles-q0x2v"
REPOSITORY_REVISION = "fcd8db46cf925c040ecd7cb6c3f54f4d4fdb7c3c"
DEFAULT_DESTINATION = Path("data/raw/vehicles-q0x2v")


def download_dataset(destination: Path = DEFAULT_DESTINATION) -> Path:
    """Download dataset files locally; Hugging Face resumes cached downloads."""
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPOSITORY_ID,
        repo_type="dataset",
        revision=REPOSITORY_REVISION,
        local_dir=str(destination),
        allow_patterns=["data.yaml", "README.dataset.txt", "train/**", "valid/**", "test/**"],
    )
    return destination


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path(os.getenv("RAW_DATASET_DIR", str(DEFAULT_DESTINATION))),
        help="Dossier local de téléchargement (ignoré par Git).",
    )
    args = parser.parse_args()
    print(f"Dataset téléchargé dans : {download_dataset(args.destination)}")


if __name__ == "__main__":
    main()
