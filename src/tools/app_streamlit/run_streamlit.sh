#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
poetry run streamlit run "$script_dir/app_annotation.py" --server.port 8501 --server.address 127.0.0.1 &
annotation_pid=$!
poetry run streamlit run "$script_dir/app_predict.py" --server.port 8502 --server.address 127.0.0.1 &
prediction_pid=$!

cleanup() {
    kill "$annotation_pid" "$prediction_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
wait "$annotation_pid" "$prediction_pid"

