#!/bin/bash
set -euo pipefail

# Aide si aucun argument
if [ "$#" -eq 0 ]; then
  echo "Utilisation : ./clean.sh [datasets] [kitti] [all]"
  echo "Supprime les dossiers spécifiés."
  exit 1
fi

# Boucle sur tous les arguments
for arg in "$@"; do
  case "$arg" in
    datasets)
      echo "🗑️ Suppression des datasets..."
      rm -rf datasets/dataset_gt/images
      rm -rf datasets/dataset_gt/labels
      rm -rf datasets/annotated
      rm datasets/dataset_gt/dataset_cnn_train.json
      rm datasets/dataset_gt/dataset_cnn_val.json
      rm datasets/dataset_gt/dataset_cnn_test.json
      ;;
    kitti)
      echo "🗑️ Suppression de dossiers KITTI..."
      rm -rf kitti/annotations_2D
      rm -rf kitti/annotations_3D
      ;;
    all)
      echo "🗑️ Suppression complète de tous les outils..."
      rm -rf kitti/annotations_2D kitti/annotations_3D
      rm -rf datasets/incorrect_annotations
      rm -rf outputs
      ;;
    *)
      echo "⚠️ Argument inconnu : $arg"
      ;;
  esac
done
