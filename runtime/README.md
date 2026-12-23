简体中文 | [English](./README_en.md)

# runtime

> 目标芯片为 NX-7100-D032-L；C++ 与 Python 入口调用同一模型包，输出 CLS/Patch token、输入副本、特征 JPG 和 timing JSON。

| 目录 | 说明 |
|---|---|
| `cpp/source/` | C++ demo、BSNN runtime wrapper 和 AArch64 可执行文件 |
| `python/source/` | Python demo 和 ctypes 直调 `libbsnnrt.so` 的 runtime wrapper |

## C++ demo

```bash
# 1. 板端先解压模型包
cd ./sesamex-nx7-dinov3
mkdir -p model/a2000l/dinov3_vits16_256_static_b1
tar -xzf model/a2000l/dinov3_vits16_256_static_b1.tgz \
  -C model/a2000l/dinov3_vits16_256_static_b1

# 2. 单帧运行
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>
```

C++ runtime 修复路径包含 `flags=0`、显式 `attr.index` 内存绑定、dataunit 长生命周期、TO_DEVICE/FROM_DEVICE sync、postprocess 后重新 acquire 输出，以及关闭时先 put dataunit。

## Python demo

```bash
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

Python 通过 ctypes 直接调用 `libbsnnrt.so`，不需要 pybsnn wheel。每次使用新的输出目录。
