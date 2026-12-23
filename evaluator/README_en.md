简体中文 | [English](./README.md)

# evaluator — Accuracy validation

> Compare the original CPU FP32 reference, ONNX Runtime CPU, and board FP16 outputs using MAE, RMSE, maximum absolute error, and cosine similarity.

## Validation standard

Fix the weight SHA-256, ONNX SHA-256/opset, deployment package SHA-256, saved board `input_fp16.bin`, and each output name/shape/dtype/layout. Convert the board FP16 input to CPU FP32; do not rebuild the comparison input from a re-encoded JPEG.

For flattened outputs:

`cosine = (a·b) / (‖a‖₂ · ‖b‖₂)`

`MAE = mean(|a-b|)`

`RMSE = sqrt(mean((a-b)^2))`

No task-level acceptance threshold was provided. Token cosine is not a classification, detection, or segmentation accuracy.

## Results

| Output | Tensor shape | CPU FP32 vs board cosine | MAE | RMSE | Max abs error | Result |
|---|---|---:|---:|---:|---:|---|
| CLS | `[1,384]` | 0.998578015 | 0.019687209 | 0.024992940 | 0.076470017 | one real image |
| Patch | `[1,256,384]` | 0.999050403 | 0.014640929 | 0.018982820 | 0.182282507 | one real image |

The C/Python board App outputs `input_fp16.bin`, `cls_fp16.bin`, and `patch_fp16.bin` byte-identically. Official golden bit-exact and benchmark records are in [../benchmarks/a2000l/dinov3.md](../benchmarks/a2000l/dinov3.md).

## Usage

```bash
# Extract the model package first, then run the Python board App
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <board_out>

# On PC, compare the actual board input and output files
python3 <comparison_script> \
  --weights conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors \
  --onnx conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  --input <board_out>/input_fp16.bin \
  --cls-board <board_out>/cls_fp16.bin \
  --patch-board <board_out>/patch_fp16.bin \
  --output-dir <comparison_output>
```
