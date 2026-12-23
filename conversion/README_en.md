简体中文 | [English](./README.md)

# conversion — Model compilation

> The safetensors checkpoint is exported through the DINOv3 timm implementation to a static ONNX model, then compiled to a BSTNNX FP16 package with the NX-7100-D032-L Docker toolchain.

```text
conversion/assets/pt/*.safetensors
  --export--> conversion/assets/onnx/*.onnx
  --bst_run--> conversion/output/a2000l/<variant>/
```

| File/directory | Purpose |
|---|---|
| `assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors` | DINOv3 ViT-S/16 F32 checkpoint |
| `assets/onnx/dinov3_vits16_256_static_b1.onnx` | Static `[1,3,256,256]` ONNX, opset 17 |
| `source_export.py` / `source_export.sh` | Export and ONNX checker/onnxsim/ORT validation script copies |
| `source_compile.sh` | NX-7100-D032-L `bst_run` compile script copy |
| `model/a2000l/` | Organized NX-7100-D032-L `.tgz` deployment package and extraction entry |

## Usage

```bash
cd ./sesamex-nx7-dinov3

# Inspect the organized assets
ls -lh conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors
ls -lh conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx

# Compile the ONNX model into a new output directory
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color

# Verify the organized deployment package
sha256sum model/a2000l/dinov3_vits16_256_static_b1.tgz
```

## Export configuration

```text
model:      vit_small_patch16_dinov3.lvd1689m
input:      [1,3,256,256]
outputs:    cls_token [1,384], patch_tokens [1,256,384]
opset:      17
validation: ONNX checker + onnxsim + ONNX Runtime CPU
```

## Compile flags

```text
bst_run -m=<onnx> -r=<result_dir> -it=f16 -salm=auto -tp -ss --no-color
```

- `-it=f16`: FP16 compilation;
- `-salm=auto`: automatic SAL selection;
- `-tp`: graph partitioning;
- `-ss`: skip simulation;
- `--no-color`: avoid ANSI control codes in logs.

Recorded result: `compile`, `dagdump`, `happy`, and `op_pack` PASS; `sim`, `compare`, and `onboard` SKIP.

## Notes

- `model/a2000l/` keeps the deployment package as a `.tgz`; extract it before board execution;
- `metadata.bin` and the remaining runtime files are inside the top-level model directory in the archive;
- JPEG preprocessing, center crop/resize, RGB conversion, normalization and FP16 packing remain in the C/Python App;
- Asset checksums are indexed by [manifest.yaml](../manifest.yaml).
