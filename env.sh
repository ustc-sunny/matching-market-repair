#!/usr/bin/env bash
# Source this file from Bash. Keep the repository root as the working directory.
cd "$(dirname "${BASH_SOURCE[0]}")" || return 1
export RDIR="$PWD/store/robot"
export CAMERA_DIR="$PWD/store/camera"
export SCALE_DIR="$PWD/store/scale"
export DELAY_DIR="$PWD/store/delay"
export SWEEP_DIR="$PWD/store/sweep"
export HISTORY_DIR="$PWD/store/history"
export PYTHONPATH="$PWD/scripts:$PWD/prep:$PWD/scale:$PWD/controls"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p store/{raw,derived} "$RDIR"/{plan,weights,raw,features,reports} "$CAMERA_DIR"/{plan,pools,reports}
