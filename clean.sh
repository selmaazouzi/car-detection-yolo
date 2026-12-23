#!/usr/bin/env bash
# Remet le dépôt dans son état de départ après une exécution du pipeline.
#
# Supprime : caches Python/pytest/mypy/ruff, .DS_Store, data/processed/ (étape 2).
# Avec --all : supprime aussi data/raw/ (dataset téléchargé à l'étape 1, ~266 Mo).
# Ne touche JAMAIS à : runs/ (résultats et poids entraînés), weights/ (poids
# préentraînés), aux fichiers .pt, à .venv/ ni à .env.
#
# Usage : ./clean.sh [--all] [--dry-run]

set -euo pipefail

usage() {
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
}

all=false
dry_run=false
for arg in "$@"; do
    case "$arg" in
        --all) all=true ;;
        -n | --dry-run) dry_run=true ;;
        -h | --help) usage; exit 0 ;;
        *) echo "Option inconnue : $arg" >&2; usage >&2; exit 2 ;;
    esac
done

# Toujours travailler depuis la racine du dépôt, quel que soit le dossier courant.
cd "$(dirname "$0")"
if [[ ! -f pyproject.toml || ! -d src ]]; then
    echo "clean.sh doit se trouver à la racine du projet car-detection-yolo." >&2
    exit 1
fi

# Supprime un chemin s'il existe (ou l'affiche seulement avec --dry-run).
remove() {
    local path=$1
    [[ -e "$path" ]] || return 0
    if $dry_run; then
        echo "[dry-run] supprimerait : $path"
    else
        rm -rf -- "$path"
        echo "supprimé : $path"
    fi
}

# Caches Python, n'importe où sauf dans les dossiers à conserver.
while IFS= read -r path; do
    remove "$path"
done < <(
    find . \( -path ./.venv -o -path ./runs -o -path ./weights -o -path ./.git \) -prune -o \
        \( -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) -prune -print \) -o \
        \( -type f \( -name .DS_Store -o -name '*.pyc' \) -print \)
)

# Dataset préparé (régénéré par `python -m src.data_prep.prepare_dataset`).
remove data/processed

if $all; then
    # Dataset brut (retéléchargé par `python -m src.data_prep.download`).
    remove data/raw
fi

# Retire data/ s'il ne reste plus rien dedans.
if [[ -d data ]] && [[ -z "$(ls -A data)" ]]; then
    remove data
fi

echo "Nettoyage terminé. Conservés : runs/, weights/, .venv/, .env$($all || echo ', data/raw/')."
