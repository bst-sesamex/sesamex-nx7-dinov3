English | [简体中文](./README_cn.md)

# DINOv3 ViT-S/16 — NX-7100-D032-L（中文部署说明）

DINOv3 ViT-S/16 自监督视觉特征 backbone 在 BST **NX-7100-D032-L** 上的静态 batch=1 部署包，提供 C++ 与 Python 两种板端 runtime 实现。

- **用途**：输出 CLS token 与 patch token 特征。
- **上游**：Meta DINOv3 ViT-S/16，LVD-1689M 预训练权重。
- **模型编译工具链**：`bst_ai_tools:2.2.0-a2000l`，FP16，`-salm=auto -tp -ss`。
- **应用交叉编译工具链**：`hanhai-sdk-manager-25-a2000l`，SDK `/opt/bstos/a2000l-noble-arm64-sdk/environment-setup-sdk`。
- **板端 runtime**：NX-7100-D032-L 用户板 runtime v1.5.7；C++/Python 直接调用 `libbsnnrt.so`。

## 1. 模型与参数

| 项目 | 结果 |
|---|---|
| 输入 | 静态 `[1,3,256,256]`；NCHW；导出 FP32，板端 FP16 |
| 输出 | `cls_token [1,384]`、`patch_tokens [1,256,384]` |
| 预处理 | JPG 解码、中心方形裁剪、resize、BGR→RGB、ImageNet mean/std、FP16 打包 |
| 后处理 | 保存 FP16 token，生成 `patch_feature.jpg` 和 `cls_feature.jpg` |
| 类别数 | 不适用；该变体没有分类 head |
| batch / opset | 静态 batch=1；ONNX opset 17，IR version 8 |

## 2. 支持的模型与板端 FPS

> 条件：NX-7100-D032-L；batch=1；100 帧 benchmark；warmup=1；parallel frame=4；`compare=1`；runtime v1.5.7。

| 模型 | 输入 | 精度 | 板端 FPS |
|---|---|---:|---:|
| `dinov3_vits16_256_static_b1` | 256×256 | FP16 | **48.11** |

> 该 FPS 来自官方 `bsnn-sampbench`，不包含完整 JPG 读图、预处理、可视化和业务后处理时间。测试环境见 [runtime_envs.md](./runtime_envs.md)，资产索引见 [manifest.yaml](./manifest.yaml)。

## 3. 目录结构

```text
├── README.md / README_cn.md / README_en.md   项目说明
├── use.md / use_en.md                         快速使用说明
├── runtime_envs.md / runtime_envs_en.md      工具链/SDK/runtime 版本
├── manifest.yaml                             原始资产和 SHA256 索引
├── conversion/                              导出、ONNX 检查、NX-7100-D032-L 编译说明
├── model/a2000l/                            NX-7100-D032-L 模型包和 model_info 合同
├── runtime/                                 C++/Python 板端 runtime 说明
├── evaluator/                               CPU / ONNX / 板端对比方法
├── benchmarks/a2000l/                       板端 benchmark 记录
├── test_data/                               输入和结果说明
└── tools/                                   复现工具索引
```

模型包仅在 `model/a2000l/` 保留压缩文件；使用前先解压到新的目录。

## 4. 模型转换

> 流程：safetensors → timm ViT-S/16 → ONNX opset 17；在 x86 主机导出并使用 ONNX Runtime CPU 验证。

导出资产：

```text
./sesamex-nx7-dinov3/conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors
./sesamex-nx7-dinov3/conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx
```

导出结果：ONNX 静态输入 256×256、opset 17；CLS 和 patch 的 ONNX Runtime CPU 数值比较最大绝对误差均小于 `1e-3`。

## 5. 模型编译

> 流程：ONNX 编译为 BSTNNX FP16；在 x86 主机上通过 NX-7100-D032-L Docker 工具链执行。

编译输入和部署包：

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

解压后模型入口：

```text
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin
```

C++ 运行：

```bash
cd ./sesamex-nx7-dinov3
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>
```

### 6.2 Python demo

> 通过 ctypes 直调 `libbsnnrt.so`，无需 pybsnn wheel。

```bash
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

### 6.3 纯推理 FPS

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

## 7. 可视化示例

输入为用户提供的 JPG；C/Python 入口保存 `patch_feature.jpg` 和 `cls_feature.jpg`。

| | 文件 |
|---|---|
| C++ Patch 特征图 | `test_data/cpp/patch_feature.jpg` |
| C++ CLS 通道图 | `test_data/cpp/cls_feature.jpg` |
| C++ 完整板端结果 | `test_data/cpp/` |
| Python 完整板端结果 | `test_data/python/` |

Patch 特征图将 256 个 patch 与中心 patch 的 cosine similarity 排列成 16×16 网格，再放大到 256×256；CLS 特征图将 384 个通道排列成 16×24 网格。

## 8. 验证标准

当前材料包含：

1. 编译器 golden 输入的官方 bit-exact benchmark；
2. 一张真实图片的 CPU FP32 / ONNX CPU / 板端 FP16 token 对比；
3. C/Python runtime 输入、两路 token 和特征图逐字节比较。

- 指标：cosine、MAE、RMSE、max absolute error；
- `cosine = (a·b) / (‖a‖₂ · ‖b‖₂)`；
- `MAE = (1/N) Σ |xᵢ − yᵢ|`；
- CPU 对比使用板端保存的 `input_fp16.bin`，不从重新编码 JPG 重建输入；
- 项目材料中未找到可验证的任务验收阈值；token cosine 不写成分类、检测或分割准确率。

| 模型 / 输出 | Shape | CPU FP32 vs board cosine | MAE | 最大绝对误差 | 结果 |
|---|---|---:|---:|---:|---|
| `dinov3_vits16_256_static_b1` / CLS | `[1,384]` | 0.998578015 | 0.019687209 | 0.076470017 | 记录到一次真实图片 |
| `dinov3_vits16_256_static_b1` / Patch | `[1,256,384]` | 0.999050403 | 0.014640929 | 0.182282507 | 记录到一次真实图片 |

详细结果见 [benchmarks/a2000l/dinov3.md](./benchmarks/a2000l/dinov3.md) 和 [evaluator/README.md](./evaluator/README.md)。

## 9. 许可

- 上游 DINOv3 源码许可应以原始 `source/LICENSE.md` 为准；本目录不改变上游许可。
- 本目录不重新分发权重文件；权重使用条款以原始权重发布协议为准。
