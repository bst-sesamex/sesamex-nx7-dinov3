[English](./README_en.md) | 简体中文

# conversion — 模型编译

> safetensors 权重通过 timm 实现导出为静态 ONNX，再经 NX-7100-D032-L Docker 工具链编译为 BSTNNX FP16 模型包。

```text
conversion/assets/pt/*.safetensors
  --export--> conversion/assets/onnx/*.onnx
  --bst_run--> conversion/output/a2000l/<variant>/
```

| 文件/目录 | 说明 |
|---|---|
| `assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors` | DINOv3 ViT-S/16 原始权重，F32 |
| `assets/onnx/dinov3_vits16_256_static_b1.onnx` | 静态 `[1,3,256,256]` ONNX，opset 17 |
| `source_export.py` / `source_export.sh` | ONNX 导出和 CPU checker/onnxsim/ORT 验证脚本副本 |
| `source_compile.sh` | NX-7100-D032-L `bst_run` 编译脚本副本 |
| `model/a2000l/` | 已整理的 NX-7100-D032-L `.tgz` 部署包和解压入口 |

## 使用方法

```bash
# 进入当前 GitLab 工程目录
cd ./sesamex-nx7-dinov3

# 1. 已整理的导出资产
ls -lh conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors
ls -lh conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx

# 2. 编译 ONNX 到新的输出目录
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color

# 3. 校验已整理的部署包
sha256sum model/a2000l/dinov3_vits16_256_static_b1.tgz
```

## 导出配置

```text
model:      vit_small_patch16_dinov3.lvd1689m
input:      [1,3,256,256]
outputs:    cls_token [1,384], patch_tokens [1,256,384]
opset:      17
validation: onnx checker + onnxsim + ONNX Runtime CPU
```

## 编译参数

```text
bst_run -m=<onnx> -r=<result_dir> -it=f16 -salm=auto -tp -ss --no-color
```

- `-it=f16`：FP16 编译；
- `-salm=auto`：SAL 自动选择；
- `-tp`：启用图切分；
- `-ss`：跳过 simulation；
- `--no-color`：不保存 ANSI 颜色控制符。

已记录编译结果：`compile`、`dagdump`、`happy`、`op_pack` PASS；`sim`、`compare`、`onboard` SKIP。

## 说明

- `model/a2000l/` 只保留 `.tgz` 压缩包；板端运行前必须先解压；
- 解压后的 `metadata.bin` 和其余 runtime 文件来自压缩包内部的顶层模型目录；
- 输入预处理不下沉 NPU；C/Python App 负责 JPG 解码、中心裁剪、resize、RGB、ImageNet 归一化和 FP16 打包；
- 导出、编译和部署资产的 SHA-256 见 [manifest.yaml](../manifest.yaml)。
