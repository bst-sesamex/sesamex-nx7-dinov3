[English](./README_en.md) | 简体中文

# evaluator — 精度验证

> 对比原始权重 CPU FP32、ONNX Runtime CPU 与板端 FP16 输出，指标为 MAE、RMSE、最大绝对误差和余弦相似度。

## 验证标准

固定以下资产和合同：

- 原始 safetensors 权重 SHA-256；
- ONNX SHA-256 和 opset；
- 编译部署包 SHA-256；
- 板端实际保存的 `input_fp16.bin`；
- 每个输出的名称、shape、dtype 和 layout。

使用同一输入，对 CLS 和 Patch 输出展平后计算：

`cosine = (a·b) / (‖a‖₂ · ‖b‖₂)`

`MAE = mean(|a-b|)`

`RMSE = sqrt(mean((a-b)^2))`

板端 FP16 输入先转换为 CPU FP32；不从重新编码后的 JPG 重建输入。当前材料未提供任务级验收阈值，token cosine 不作为分类、检测或分割准确率。

## 实测结果

| 输出 | Shape | CPU FP32 vs board cosine | MAE | RMSE | 最大绝对误差 | 结果 |
|---|---|---:|---:|---:|---:|---|
| CLS | `[1,384]` | 0.998578015 | 0.019687209 | 0.024992940 | 0.076470017 | 一张真实图片 |
| Patch | `[1,256,384]` | 0.999050403 | 0.014640929 | 0.018982820 | 0.182282507 | 一张真实图片 |

C/Python 新版 App 的 `input_fp16.bin`、`cls_fp16.bin`、`patch_fp16.bin` 逐字节一致。官方 golden 输入的 bit-exact 和 benchmark 记录见 [../benchmarks/a2000l/dinov3.md](../benchmarks/a2000l/dinov3.md)。

## 使用方法

```bash
# 1. 板端：解压 model/a2000l/*.tgz 后运行 C 或 Python App
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <board_out>

# 2. PC：使用板端实际保存的 FP16 输入和输出运行对比脚本
python3 <comparison_script> \
  --weights conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors \
  --onnx conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  --input <board_out>/input_fp16.bin \
  --cls-board <board_out>/cls_fp16.bin \
  --patch-board <board_out>/patch_fp16.bin \
  --output-dir <comparison_output>
```

