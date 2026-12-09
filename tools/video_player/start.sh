#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUDA_PYTHON="$SCRIPT_DIR/../../.venv-video-player-cuda/bin/python"
PYTHON_BIN="${VIDEO_PLAYER_PYTHON:-${ARMOR_LABELER_PYTHON:-}}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "$CUDA_PYTHON" ]]; then
        PYTHON_BIN="$CUDA_PYTHON"
    else
        PYTHON_BIN=python3
    fi
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/app.py" "$@"
