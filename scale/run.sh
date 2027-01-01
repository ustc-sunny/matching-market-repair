#!/usr/bin/env bash
# Run from the project root after loading env.sh.
set -euo pipefail
mode=${1:-help}
case "$mode" in
  build|test|scale|delay|finite|degree|chains|all) ;;
  *) echo 'Usage: bash scale/run.sh {build|test|scale|delay|finite|degree|chains|all} [workers]' >&2; exit 2 ;;
esac
: "${CAMERA_DIR:?source env.sh first}" "${SCALE_DIR:?source env.sh first}" "${DELAY_DIR:?source env.sh first}"
: "${SWEEP_DIR:?source env.sh first}" "${HISTORY_DIR:?source env.sh first}"
export SCALE_WORKERS=${2:-1} DEGREE_DIR="$SWEEP_DIR/degree" FINITE_DIR="$HISTORY_DIR/finite"
[[ $SCALE_WORKERS =~ ^[1-8]$ ]] || { echo 'Use 1 to 8 workers' >&2; exit 2; }
[[ -f scale/event_engine.cpp ]] || { echo 'Run from the repository root' >&2; exit 2; }
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -c 'import sys; sys.exit("Enable Python assertions") if not __debug__ else None'
for dir in "$SCALE_DIR" "$DELAY_DIR" "$DEGREE_DIR" "$FINITE_DIR"; do
    mkdir -p "$dir"/{plan,raw,reports}
done
build_engine() {
    mkdir -p "$DELAY_DIR/code"
    local lib="$DELAY_DIR/code/event_engine.so"
    if [[ ! -f "$lib" || scale/event_engine.cpp -nt "$lib" || scale/certificate.h -nt "$lib" ]]; then
        "${CXX:-g++}" -O3 -ffp-contract=off -shared -fPIC -std=c++17 scale/event_engine.cpp -o "$lib.tmp"
        mv "$lib.tmp" "$lib"
    fi
}
if [[ $mode == build ]]; then build_engine; exit 0; fi
[[ -s "$CAMERA_DIR/pools/wrist.jsonl" ]] || { echo 'Prepare the wrist score-duration pool first' >&2; exit 2; }
if [[ $mode != scale && $mode != chains ]]; then build_engine; fi
if [[ $mode == test || $mode == all ]]; then
    python3 -u -m quota_pack
    python3 -u -m check_engine
fi
if [[ $mode == scale || $mode == all ]]; then
    python3 -u -m connected
    python3 -u -m check_connected
fi
if [[ $mode == delay || $mode == all ]]; then
    [[ -f "$SCALE_DIR/plan/scale_checked.json" ]] || { echo 'Run scale first' >&2; exit 2; }
    python3 -u -m delayed "$SCALE_WORKERS"
    python3 -u -m delay_report
fi
if [[ $mode == finite || $mode == all ]]; then
    [[ -f "$DELAY_DIR/reports/delay_summary.csv" ]] || { echo 'Run delay first' >&2; exit 2; }
    for stage in register preflight base medium large report; do
        python3 -u -m finite_history "$stage" "$SCALE_WORKERS"
    done
    python3 -u -m witnesses
    python3 -u -m terminal_boxes
fi
if [[ $mode == degree || $mode == all ]]; then
    python3 -u -m degrees run "$SCALE_WORKERS"
    python3 -u -m degree_report
fi
if [[ $mode == chains || $mode == all ]]; then
    python3 -u -m sequences run "$SCALE_WORKERS"
    python3 -u -m sequences check "$SCALE_WORKERS"
    python3 -u -m sequence_report
fi
