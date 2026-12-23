#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS="$DIR/../weights/vit_small_patch16_dinov3.lvd1689m.safetensors"
TIMM=${TIMM_SOURCE:-$DIR/vendor}
OUT="$DIR/dinov3_vits16_256_static_b1.onnx"
[[ ! -e "$OUT" && ! -e "$DIR/export.log" ]] || { printf 'Output or log exists; use a fresh directory.\n' >&2; exit 1; }
export PYTHONPATH="$TIMM${PYTHONPATH:+:$PYTHONPATH}"
export XFORMERS_DISABLED=1
python "$DIR/export.py" --weights "$WEIGHTS" --output "$OUT" 2>&1 | tee "$DIR/export.log"
sha256sum "$WEIGHTS" "$OUT" | tee "$DIR/sha256sums.txt"
