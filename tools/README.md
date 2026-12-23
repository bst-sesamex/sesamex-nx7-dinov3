[English](./README_en.md) | 简体中文

# tools — 辅助脚本

| 脚本/入口 | 用途 |
|---|---|
| `conversion/source_export.sh` | 导出 ONNX，并运行 checker/onnxsim/ONNX Runtime CPU 检查 |
| `conversion/source_compile.sh` | 使用 `bst_run` 编译 NX-7100-D032-L FP16 模型包 |
| `runtime/cpp/source/build.sh` | 构建 C++ runtime App |
| `app/package.sh` | 生成板端 App bundle |
| `evaluator/source/compare_cpu_board.py` | CPU FP32 / ONNX CPU / 板端 token 数值对比 |

典型流程：

```bash
cd ./sesamex-nx7-dinov3

# 1. 使用 conversion 中的导出脚本副本
bash conversion/source_export.sh

# 2. 编译 ONNX 到新的输出目录
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color

# 3. 构建 C++ runtime
bash runtime/cpp/source/build.sh

# 4. 运行 C++/Python App，生成新的结果目录
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```
