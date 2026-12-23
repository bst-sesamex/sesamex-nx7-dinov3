[English](./README_en.md) | 简体中文

# DINOv3 ViT-S/16 — NX-7100-D032-L

DINOv3 ViT-S/16 自监督视觉特征 backbone 在 BST **NX-7100-D032-L** 上的部署文档 —— 静态 batch=1 FP16 编译包，提供 C++ 与 Python 板端 runtime demo，并输出 CLS/Patch 特征 token 与 JPG 特征图。

- **用途**：输出整图 CLS token 与 16×16 patch token，面向图像检索、相似度分析及下游视觉任务特征提取。
- **上游**：Meta DINOv3 ViT-S/16，LVD-1689M 预训练权重；导出使用与本地权重键名匹配的 timm 快照。
- **模型编译工具链**：`bst_ai_tools:2.2.0-a2000l`，FP16，`-salm=auto -tp -ss`。
- **应用交叉编译工具链**：`hanhai-sdk-manager-25-a2000l`，SDK `/opt/bstos/a2000l-noble-arm64-sdk/environment-setup-sdk`，使用环境脚本提供的 `$CC/$CXX` 交叉编译 AArch64 C++ App。
- **板端 runtime**：NX-7100-D032-L 用户板日志 runtime v1.5.7；C++ 与 Python 均直接调用 `libbsnnrt.so`。

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | `[1,3,256,256]`，RGB、NCHW；App 输入为 JPG，经中心方形裁剪和 resize |
| 预处理 | `/255`、RGB 转换、ImageNet mean/std 归一化，FP16 打包；不下沉 NPU |
| 输出 | `cls_token [1,384]`；`patch_tokens [1,256,384]` |
| Patch 网格 | `16×16=256` 个 patch；CLS 和 4 个 register token 不包含在 patch 输出中 |
| 后处理 | 保存 FP16 token；生成 patch cosine 特征图和 CLS 通道特征图 |
| 类别数 | 不适用；该 backbone 不包含分类 head |
| 精度 | ONNX FP32；NX-7100-D032-L runtime FP16 |
| batch / opset | 静态 batch=1；ONNX opset 17，IR version 8 |

> `patch_feature.jpg` 是各 patch 与中心 patch 的 cosine 相似度图，不是目标检测或语义分割结果；`cls_feature.jpg` 是 384 个 CLS 通道的网格可视化，没有图像空间含义。

## 2. 支持的模型与板端 FPS

> 测试条件：NX-7100-D032-L，batch 1。官方 benchmark 日志配置为 100 帧、warmup=1、parallel frame=4、`compare=1`。

| 模型 | 输入 | 精度 | 板端 FPS |
|---|---|---:|---:|
| `dinov3_vits16_256_static_b1` | 256×256 | FP16 | **48.11** |

> 该 FPS 来自官方 `bsnn-sampbench` benchmark，日志同时开启 compare；它不是完整 JPG 读图、预处理和后处理的端到端 FPS。runtime 版本和测试记录见 [runtime_envs.md](./runtime_envs.md) 与 [benchmarks/README.md](./benchmarks/README.md)。

## 3. 目录结构

```text
├── README.md / README_cn.md / README_en.md   本文件（中文 / 中文长版 / English）
├── use.md / use_en.md                         快速使用说明
├── runtime_envs.md / runtime_envs_en.md      工具链/SDK/runtime 版本
├── manifest.yaml                             原始资产和 SHA256 索引
├── conversion/                              导出、ONNX 检查、NX-7100-D032-L 编译说明
├── model/a2000l/                            NX-7100-D032-L 部署包和 model_info 合同
├── runtime/                                 C++/Python 板端 runtime 说明
├── evaluator/                               CPU FP32 / ONNX CPU / 板端对比
├── benchmarks/a2000l/                       官方 benchmark 记录
├── test_data/                               输入和结果说明
└── tools/                                   复现工具索引
```

本目录使用原有 GitLab 输出目录中的普通文件；大型权重、ONNX、部署包和板端二进制继续由 `manifest.yaml` 指向目标项目原始位置，不在本次文档重建中复制。

## 4. 模型转换

> 流程：safetensors → timm ViT-S/16 → ONNX opset 17；在 x86 主机导出并使用 ONNX Runtime CPU 验证。

导出资产路径：

```text
./sesamex-nx7-dinov3/conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors
./sesamex-nx7-dinov3/conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx
```

该 ONNX 文件为静态 256×256、opset 17。

导出使用本地权重和归档 timm 快照，`strict=True` 加载成功；导出后运行 ONNX checker、onnxsim 和 ONNX Runtime CPU 数值比较。CLS 和 patch 的导出比较最大绝对误差均小于 `1e-3`。

## 5. 模型编译

> 流程：ONNX 编译为 BSTNNX FP16；在 x86 主机上通过 NX-7100-D032-L Docker 工具链执行。

编译输入和部署包路径：

```text
./sesamex-nx7-dinov3/conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1.tgz
```

核心编译命令：

```bash
cd ./sesamex-nx7-dinov3
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color
```

编译结果：`compile`、`dagdump`、`happy`、`op_pack` PASS；`sim`、`compare`、`onboard` SKIP。

## 6. 板端测试

> 测试环境：NX-7100-D032-L，Ubuntu 24.04 aarch64；板端需提供 `libbsnnrt.so.1`、OpenCV 4.x，以及 Python 3、NumPy、OpenCV `cv2`（Python 入口）。

### 6.1 C++ demo

先解压模型包：

```bash
cd ./sesamex-nx7-dinov3
mkdir -p model/a2000l/dinov3_vits16_256_static_b1
tar -xzf model/a2000l/dinov3_vits16_256_static_b1.tgz \
  -C model/a2000l/dinov3_vits16_256_static_b1
```

解压后模型入口为：

```text
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin
```

C++ 运行命令：

```bash
cd ./sesamex-nx7-dinov3
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>
```

C++ runtime 使用 DINOv2 已验证的修复路径：`flags=0`、显式 input/output memory binding、模型生命周期 dataunit、cache sync、postprocess 后重新 acquire output。

### 6.2 Python demo

> 通过 ctypes 直调 `libbsnnrt.so`，无需 pybsnn wheel。

Python 运行命令：

```bash
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

C/Python 入口均保存：

```text
input_original.jpg
input_crop.jpg
input_fp16.bin
cls_fp16.bin
patch_fp16.bin
patch_feature.jpg
cls_feature.jpg
timing.json
```

### 6.3 纯推理 FPS

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

官方 benchmark 的 compare、parallel frame、warmup 和 save-output 配置应与日志一起记录。官方 benchmark FPS 不包含完整业务端到端时间。

## 7. 可视化示例

输入为用户提供的 JPG。C/Python 入口保存两类特征图：

| | 文件 |
|---|---|
| C++ Patch 特征图 | `test_data/cpp/patch_feature.jpg` |
| C++ CLS 通道图 | `test_data/cpp/cls_feature.jpg` |
| C++ 完整板端结果 | `test_data/cpp/` |
| Python 完整板端结果 | `test_data/python/` |

Patch 图将 256 个 patch 与中心 patch 的 cosine similarity 排列成 16×16 网格，再最近邻放大到 256×256；CLS 图将 384 个通道排列成 16×24 网格。

## 8. 验证标准

当前材料包含：

1. 编译器 golden 输入的官方 bit-exact benchmark；
2. 一张真实图片的 CPU FP32 / ONNX CPU / 板端 FP16 token 对比；
3. C/Python runtime 输入、两路 token 和特征图逐字节比较。

- 指标：cosine、MAE、RMSE、max absolute error；
- `cosine = (a·b) / (‖a‖₂ · ‖b‖₂)`；
- `MAE = (1/N) Σ |xᵢ − yᵢ|`；
- CPU 对比使用板端 App 实际保存的 `input_fp16.bin`，不从重新编码 JPG 重建输入；
- 项目材料中未找到可验证的任务验收阈值；token cosine 不写成分类、检测或分割准确率。

| 模型 / 输出 | Shape | CPU FP32 vs board cosine | MAE | 最大绝对误差 | 结果 |
|---|---|---:|---:|---:|---|
| `dinov3_vits16_256_static_b1` / CLS | `[1,384]` | 0.998578015 | 0.019687209 | 0.076470017 | 记录到一次真实图片 |
| `dinov3_vits16_256_static_b1` / Patch | `[1,256,384]` | 0.999050403 | 0.014640929 | 0.182282507 | 记录到一次真实图片 |

详细结果见 [benchmarks/a2000l/dinov3.md](./benchmarks/a2000l/dinov3.md) 和 [evaluator/README.md](./evaluator/README.md)。

## 9. 许可

- 上游 DINOv3 源码许可应以原始 `source/LICENSE.md` 为准；本目录不改变上游许可。
- 本目录不重新分发权重文件；权重使用条款以原始权重发布协议为准。
