简体中文 | [English](./README.md)

# tools — Helper scripts

| Script/entry | Purpose |
|---|---|
| `conversion/source_export.sh` | Export ONNX and run checker/onnxsim/ONNX Runtime CPU checks |
| `conversion/source_compile.sh` | Compile the NX-7100-D032-L FP16 package with `bst_run` |
| `runtime/cpp/source/build.sh` | Build the C++ runtime App |
| `app/package.sh` | Create the board App bundle |
| `evaluator/source/compare_cpu_board.py` | Compare CPU FP32, ONNX CPU and board tokens |

Typical flow:

```bash
cd ./sesamex-nx7-dinov3

# 1. Use the organized export script copy
bash conversion/source_export.sh

# 2. Compile the ONNX model into a new output directory
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color

# 3. Build the C++ runtime
bash runtime/cpp/source/build.sh

# 4. Run the Python/C++ App into a new result directory
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```
