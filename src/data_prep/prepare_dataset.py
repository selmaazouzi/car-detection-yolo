"""Filtre le dataset YOLO source pour ne garder que les annotations de voitures."""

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
# Clés du data.yaml YOLO, réutilisées comme noms des dossiers de sortie.
SPLITS = ("train", "val", "test")


def _class_names(raw_names: object) -> list[str]:
    """Renvoie la liste des noms de classes, rangée par ID.

    Le champ `names` du data.yaml peut être une liste (`[bus, car]`)
    ou un dictionnaire (`{0: bus, 1: car}`) : on ramène les deux formats à une liste.
    """
    if isinstance(raw_names, dict):
        return [str(raw_names[key]) for key in sorted(raw_names, key=lambda key: int(key))]
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    raise ValueError("La clé `names` de data.yaml doit être une liste ou un dictionnaire.")


def prepare_dataset(source: Path, destination: Path, target_class: str = "car") -> dict[str, int]:
    """Crée un dataset YOLO à une seule classe (`car`) à partir du dataset source.

    Copie toutes les images, ne garde que les boîtes de la classe cible (renumérotée en 0)
    et écrit un nouveau data.yaml. Les images sans voiture sont gardées avec un label vide.
    Renvoie le nombre d'images et de boîtes par split.
    """
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()

    # 1. Vérifier que la source existe et que la sortie est vide (on n'écrase rien).
    source_config_path = source / "data.yaml"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Configuration du dataset introuvable : {source_config_path}")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Le dossier de sortie n'est pas vide : {destination}. "
            "Choisis un autre PREPARED_DATASET_DIR ou vide-le manuellement."
        )

    # 2. Lire le data.yaml source et trouver l'ID de la classe cible.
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

    # 3. Lister les images de chaque split et vérifier qu'elles ont toutes un label,
    #    avant d'écrire quoi que ce soit : une source incomplète ne laisse jamais
    #    une sortie à moitié écrite.
    split_images: dict[str, tuple[Path, list[Path]]] = {}
    missing_labels: list[Path] = []
    for output_split in SPLITS:
        relative_images = source_config.get(output_split)
        if not relative_images:
            if output_split == "test":  # le split test est facultatif
                continue
            raise ValueError(f"Clé `{output_split}` absente de {source_config_path}")
        source_images = source_root / relative_images
        if not source_images.is_dir():
            raise FileNotFoundError(f"Dossier d'images introuvable : {source_images}")
        source_labels = source_images.parent / "labels"
        images = [
            path
            for path in sorted(source_images.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        # Un fichier label absent n'est pas un négatif : c'est en général un téléchargement
        # interrompu. Les vrais négatifs ont un fichier label vide.
        missing_labels += [path for path in images if not (source_labels / f"{path.stem}.txt").is_file()]
        split_images[output_split] = (source_labels, images)
    if missing_labels:
        examples = "\n".join(f"  - {path}" for path in missing_labels[:5])
        raise FileNotFoundError(
            f"{len(missing_labels)} image(s) sans fichier label, par exemple :\n{examples}\n"
            "Le téléchargement est probablement incomplet : relance `python -m src.data_prep.download`."
        )

    # 4. Copier chaque image et écrire son label filtré (seulement la classe cible, ID 0).
    for output_split, (source_labels, images) in split_images.items():
        output_images = destination / output_split / "images"
        output_labels = destination / output_split / "labels"
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image_path in images:
            source_label = source_labels / f"{image_path.stem}.txt"
            output_label = output_labels / f"{image_path.stem}.txt"
            kept_labels: list[str] = []
            # Format YOLO d'une ligne : `classe x_centre y_centre largeur hauteur`.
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

    # 5. Écrire le data.yaml du nouveau dataset, celui que lira l'entraînement YOLO.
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
    """Point d'entrée en ligne de commande : lit les chemins (.env ou arguments),
    prépare le dataset et affiche les comptes par split."""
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
