#!/usr/bin/env bash
# Fetch the pinned annotations and encoder. Episode media is selected separately.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh

fetch() {
    local url=$1 out=$2 sum=$3 part=$2.part
    if [[ -e $out ]]; then
        printf '%s  %s\n' "$sum" "$out" | sha256sum --check
        return
    fi
    if [[ ! -f $part ]] || ! printf '%s  %s\n' "$sum" "$part" | sha256sum --check --status; then
        curl --fail --show-error --location --proto '=https' --proto-redir '=https' \
            --retry 4 --connect-timeout 30 --speed-limit 128 --speed-time 120 \
            --continue-at - --output "$part" "$url" || {
                echo "Transfer incomplete. Retry this command to resume $part." >&2
                exit 1
            }
    fi
    printf '%s  %s\n' "$sum" "$part" | sha256sum --check
    mv -- "$part" "$out"
}

base=https://huggingface.co/KarlP/droid/resolve/bcb840c3b496533e0adf548a54b51f2f00057837
case ${1:-all} in
    all|annotations|weights) ;;
    *) echo "Usage: bash prep/download_inputs.sh [all|annotations|weights]" >&2; exit 2 ;;
esac
if [[ ${1:-all} != weights ]]; then
    fetch "$base/droid_language_annotations.json" store/raw/droid_language_annotations.json \
        7e99afa1b23f4773dea6a065e020cb02f2bdb60a2183c5cbead6071007a1c473
    fetch "$base/keep_ranges_1_0_1.json" store/raw/keep_ranges_1_0_1.json \
        efee695f8228fe19d4f01767b95ab612084c499c8a59421c5f3d2c7ad5f3625e
fi
if [[ ${1:-all} != annotations ]]; then
    fetch https://download.pytorch.org/models/resnet18-f37072fd.pth \
        "$RDIR/weights/resnet18-f37072fd.pth" \
        f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
fi
