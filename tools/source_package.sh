#!/usr/bin/env bash
set -euo pipefail
APP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd -- "$APP/.." && pwd)
MODEL_DIR="$PROJECT/dinov3_vits16_256_static_b1/Result_dir_static_b1_tp_ss/dinov3_vits16_256_static_b1"
OUT=${1:-"$APP/dinov3_board_bundle.tar.gz"}
[[ ! -e "$OUT" ]] || { printf 'Refusing to overwrite %s\n' "$OUT" >&2; exit 1; }
tar -czf "$OUT" -C "$PROJECT" app/README.md app/c/dinov3_app \
  app/python/bsnn_runtime.py app/python/dinov3_app.py \
  -C "$MODEL_DIR" dinov3_vits16_256_static_b1.tgz
sha256sum "$OUT"
