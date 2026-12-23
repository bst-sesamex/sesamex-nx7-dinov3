#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL="$DIR/dinov3_vits16_256_static_b1.onnx"
RESULT="$DIR/Result_dir_static_b1_tp_ss"
CONTAINER="${BST_COMPILE_CONTAINER:-bst_ai_tools_2.2.0-a2000l}"
DATE="${COMPILE_DATE:-$(date +%Y%m%d)}"
LOG="$DIR/log_dinov3_vits16_256_static_b1_a2000l_2.2.0_tp_ss_${DATE}.txt"

[[ -f "$MODEL" ]] || { printf 'Missing model: %s\n' "$MODEL" >&2; exit 1; }
[[ ! -e "$RESULT" ]] || { printf 'Result directory exists; refusing to overwrite: %s\n' "$RESULT" >&2; exit 1; }
[[ ! -e "$LOG" ]] || { printf 'Log exists; refusing to overwrite: %s\n' "$LOG" >&2; exit 1; }

docker inspect "$CONTAINER" >/dev/null
printf '%s\n' \
  "container=$CONTAINER" \
  "model=$MODEL" \
  "result=$RESULT" \
  "log=$LOG" \
  'command=bst_run -m=<model> -r=<result> -it=f16 -salm=auto -tp -ss --no-color' | tee "$LOG"
docker exec -i -w "$DIR" "$CONTAINER" bash -lc \
  "set -o pipefail; bst_run -m='$MODEL' -r='$RESULT' -it=f16 -salm=auto -tp -ss --no-color 2>&1 | tee -a '$LOG'; exit \${PIPESTATUS[0]}"
