"""Filter the source YOLO dataset to car-only labels."""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import yaml
from dotenv import load_dotenv

DEFAULT_SOURCE = Path("data/raw/vehicles-q0x2v")
DEFAULT_DESTINATION = Path("data/processed/car-detection")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": "train", "val": "valid", "test": "test"}


def _class_names(raw_names: object) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names[key]) for key in sorted(raw_names, key=lambda key: int(key))]
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    raise ValueError("La clé `names` de data.yaml doit être une liste ou un dictionnaire.")


def prepare_dataset(source: Path, destination: Path, target_class: str = "car") -> dict[str, int]:
    """Create a YOLO dataset with one class, retaining empty-label negatives."""
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    source_config_path = source / "data.yaml"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Configuration du dataset introuvable : {source_config_path}")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide : {destination}. "
            "Choisis un autre PREPARED_DATASET_DIR ou vide-le manuellement."
        )

    with source_config_path.open(encoding="utf-8") as stream:
        source_config = yaml.safe_load(stream)
    names = _class_names(source_config.get("names"))
    matching_ids = [index for index, name in enumerate(names) if name.casefold() == target_class.casefold()]
    if not matching_ids:
        raise ValueError(f"Classe `{target_class}` absente des classes source : {names}")
    class_id = matching_ids[0]

    source_root = Path(source_config.get("path", "."))
    if not source_root.is_absolute():
        source_root = source / source_root
    counts: Counter[str] = Counter()

    for output_split, source_split in SPLITS.items():
        source_images = source_root / source_config[source_split]
        source_labels = source_images.parent / "labels"
        output_images = destination / output_split / "images"
        output_labels = destination / output_split / "labels"
        if not source_images.is_dir():
            if output_split == "test" and not source_config.get(source_split):
                continue
            raise FileNotFoundError(f"Dossier d'images introuvable : {source_images}")
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(source_images.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            source_label = source_labels / f"{image_path.stem}.txt"
            output_label = output_labels / f"{image_path.stem}.txt"
            kept_labels: list[str] = []
            if source_label.is_file():
                for line_number, line in enumerate(source_label.read_text(encoding="utf-8").splitlines(), 1):
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        raise ValueError(f"Annotation invalide : {source_label}:{line_number}")
                    try:
                        source_class_id = int(float(parts[0]))
                    except ValueError as error:
                        raise ValueError(f"Classe invalide : {source_label}:{line_number}") from error
                    if source_class_id == class_id:
                        kept_labels.append("0 " + " ".join(parts[1:]))
            shutil.copy2(image_path, output_images / image_path.name)
            output_label.write_text("\n".join(kept_labels) + ("\n" if kept_labels else ""), encoding="utf-8")
            counts[output_split] += 1
            counts[f"{output_split}_car_boxes"] += len(kept_labels)

    destination.mkdir(parents=True, exist_ok=True)
    output_config = {
        "path": str(destination),
        "train": "train/images",
        "val": "val/images",
        "names": [target_class],
        "nc": 1,
    }
    if (destination / "test" / "images").is_dir():
        output_config["test"] = "test/images"
    with (destination / "data.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(output_config, stream, sort_keys=False, allow_unicode=True)
    return dict(counts)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(os.getenv("RAW_DATASET_DIR", str(DEFAULT_SOURCE))))
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path(os.getenv("PREPARED_DATASET_DIR", str(DEFAULT_DESTINATION))),
    )
    args = parser.parse_args()
    counts = prepare_dataset(args.source, args.destination)
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"Configuration YOLO : {args.destination.resolve() / 'data.yaml'}")


if __name__ == "__main__":
    main()
