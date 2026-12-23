#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CONTAINER=${SDK_CONTAINER:-hanhai-sdk-manager-25-a2000l}
CONTAINER_DIR=/workspace/models/15_dinov3-small-a2000l/app/c
if [[ -e "$DIR/dinov3_app" ]]; then
    printf 'Refusing to overwrite existing artifact: %s\n' "$DIR/dinov3_app" >&2
    exit 1
fi

docker exec -i -w "$CONTAINER_DIR" "$CONTAINER" bash -lc '
  set -eo pipefail
  source /opt/bstos/a2000l-noble-arm64-sdk/environment-setup-sdk
  flags="-O2 -Wall -Wextra"
  $CC $flags -std=c11 -fPIC -c engine.c -o engine.o
  opencv_lib="$SDKTARGETSYSROOT/usr/lib/aarch64-linux-gnu"
  $CXX $flags -std=c++17 -I../deps/opencv4 main.cpp engine.o \
    "$opencv_lib/libopencv_imgcodecs.so.406" \
    "$opencv_lib/libopencv_imgproc.so.406" \
    "$opencv_lib/libopencv_core.so.406" \
    "$opencv_lib/lapack/liblapack.so.3" "$opencv_lib/blas/libblas.so.3" \
    -lbsnnrt -o dinov3_app
  rm -f engine.o
'
file "$DIR/dinov3_app"
readelf -d "$DIR/dinov3_app" | grep NEEDED
