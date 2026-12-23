简体中文 | [English](./runtime_envs_en.md)

# runtime_envs — 实测环境记录

## 板端 runtime

```text
libbsnnrt: v1.5.7 (2026-12-1) — BSNN runtime 0.13 API
chip:       BST NX-7100-D032-L, aarch64
OS:         Ubuntu 24.04 aarch64
OpenCV:     4.6.x
benchmark:  /userdata/bsnn/app/bsnn-sampbench
kernel:     bstnpu-v1.1.4
firmware:   master-v1.3.3
```

## 主机模型编译工具链

```text
docker image: bst_ai_tools:2.2.0-a2000l
container:    bst_ai_tools_2.2.0-a2000l
precision:    FP16 (-it=f16)
compile:      -salm=auto -tp -ss --no-color
```

## 应用交叉编译工具链

```text
docker image: hanhai-sdk-manager:25-a2000l
container:    hanhai-sdk-manager-25-a2000l
SDK:          /opt/bstos/a2000l-noble-arm64-sdk/environment-setup-sdk
C/C++ target: ARM AArch64
OpenCV:       4.6.x development headers and NX-7100-D032-L sysroot libraries
```

## 导出环境

```text
torch:        2.6.0+cu124
onnx:         1.16.2
onnxruntime:  1.18.1 (CPUExecutionProvider)
onnxsim:      0.4.36
safetensors:  0.8.0
Python:       3.10
model:        timm vit_small_patch16_dinov3.lvd1689m
ONNX opset:   17
```
