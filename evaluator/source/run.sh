#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VARIANT=$(cd -- "$DIR/.." && pwd)
PROJECT=$(cd -- "$VARIANT/.." && pwd)
OUT=${1:-"$DIR/run_20261215"}
[[ ! -e "$OUT" ]] || { printf 'Output already exists: %s\n' "$OUT" >&2; exit 1; }
mkdir "$OUT"
python "$DIR/compare_cpu_board.py" \
  --weights "$PROJECT/weights/vit_small_patch16_dinov3.lvd1689m.safetensors" \
  --onnx "$VARIANT/dinov3_vits16_256_static_b1.onnx" \
  --input "$VARIANT/Result_dir_static_b1_tp_ss/dinov3_vits16_256_static_b1/linear_input/linear_in_tid0.bin" \
  --cls-board "$VARIANT/bsnnsambench_board_result/linear_out_tid0.brd_infer.bin" \
  --patch-board "$VARIANT/bsnnsambench_board_result/linear_out_tid1.brd_infer.bin" \
  --timm-source "$VARIANT/vendor" --output-dir "$OUT" 2>&1 | tee "$OUT/run.log"
