简体中文 | [English](./README.md)

# runtime

> Target: BST NX-7100-D032-L. C++ and Python call the same model package and produce CLS/Patch tokens, input copies, feature JPGs, and timing JSON.

| Directory | Description |
|---|---|
| `cpp/source/` | C++ demo, BSNN runtime wrapper, and AArch64 executable |
| `python/source/` | Python demo and ctypes `libbsnnrt.so` runtime wrapper |

## C++ demo

```bash
# 1. Extract the model package on the board
cd ./sesamex-nx7-dinov3
mkdir -p model/a2000l/dinov3_vits16_256_static_b1
tar -xzf model/a2000l/dinov3_vits16_256_static_b1.tgz \
  -C model/a2000l/dinov3_vits16_256_static_b1

# 2. Run one frame
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>
```

The runtime follows the DINOv2-validated path: `flags=0`, explicit `attr.index` memory binding, a long-lived dataunit, TO_DEVICE/FROM_DEVICE synchronization, output re-acquisition after postprocess, and dataunit release before bound-memory destruction.

## Python demo

```bash
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

The Python entry point calls `libbsnnrt.so` through ctypes and does not require a pybsnn wheel. Use a new output directory for each run.
