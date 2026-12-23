简体中文 | [English](./README.md)

# DINOv3 ViT-S/16 — NX-7100-D032-L

Deployment documentation for the DINOv3 ViT-S/16 self-supervised visual feature backbone on BST NX-7100-D032-L, static batch 1, with C++ and Python board runtime implementations.

- **Purpose**: produce CLS and patch visual feature tokens.
- **Upstream**: Meta DINOv3 ViT-S/16, LVD-1689M pretrained weights.
- **Model compiler**: `bst_ai_tools:2.2.0-a2000l`, FP16, `-salm=auto -tp -ss`.
- **Application cross-compiler**: `hanhai-sdk-manager-25-a2000l`, SDK `/opt/bstos/a2000l-noble-arm64-sdk/environment-setup-sdk`.
- **Board runtime**: NX-7100-D032-L user-board log, runtime v1.5.7; C++ and Python call `libbsnnrt.so` directly.

## 1. Model & parameters

| Item | Value |
|---|---|
| Input | static `[1,3,256,256]`, RGB NCHW; FP32 ONNX / FP16 board contract |
| Output | `cls_token [1,384]`, `patch_tokens [1,256,384]` |
| Pre-processing | JPEG decode, center square crop, resize, BGR→RGB, ImageNet mean/std, FP16 packing |
| Post-processing | Save FP16 tokens, `patch_feature.jpg`, and `cls_feature.jpg` |
| Classes | Not applicable; this backbone has no classification head |
| Batch / opset | static batch 1; ONNX opset 17, IR version 8 |

## 2. Supported model & on-board FPS

> NX-7100-D032-L, batch 1, 100 frames, warmup 1, parallel frame 4, `compare=1`, save output 0, runtime v1.5.7.

| Model | Input | Precision | FPS |
|---|---|---:|---:|
| `dinov3_vits16_256_static_b1` | 256×256 | FP16 | **48.11** |

This is the official `bsnn-sampbench` model benchmark and does not include complete JPEG decoding, application preprocessing, visualization, or downstream post-processing. See [runtime_envs_en.md](./runtime_envs_en.md) and [manifest.yaml](./manifest.yaml).

## 3. Layout

```text
├── README.md / README_cn.md / README_en.md
├── use.md / use_en.md
├── runtime_envs.md / runtime_envs_en.md
├── manifest.yaml
├── conversion/
├── model/a2000l/
├── runtime/{cpp,python}/
├── evaluator/
├── benchmarks/a2000l/
├── test_data/
└── tools/
```

The model directory keeps the deployment package as a compressed archive. Extract it before board execution.

## 4. Conversion

Export assets:

```text
./sesamex-nx7-dinov3/conversion/assets/pt/vit_small_patch16_dinov3.lvd1689m.safetensors
./sesamex-nx7-dinov3/conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx
```

The exported ONNX is static 256×256, opset 17, and was checked with ONNX checker, onnxsim, and ONNX Runtime CPU.

## 5. Compile

Compile input and package:

```text
./sesamex-nx7-dinov3/conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1.tgz
```

Core command:

```bash
cd ./sesamex-nx7-dinov3
mkdir -p conversion/output/a2000l/dinov3_vits16_256_static_b1
bst_run \
  -m=conversion/assets/onnx/dinov3_vits16_256_static_b1.onnx \
  -r=conversion/output/a2000l/dinov3_vits16_256_static_b1 \
  -it=f16 -salm=auto -tp -ss --no-color
```

Recorded result: `compile`, `dagdump`, `happy`, and `op_pack` PASS; `sim`, `compare`, and `onboard` SKIP.

## 6. On-board test

### 6.1 C++ demo

Extract the model package:

```bash
cd ./sesamex-nx7-dinov3
mkdir -p model/a2000l/dinov3_vits16_256_static_b1
tar -xzf model/a2000l/dinov3_vits16_256_static_b1.tgz \
  -C model/a2000l/dinov3_vits16_256_static_b1
```

Run the C++ app:

```bash
cd ./sesamex-nx7-dinov3
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>
```

The runtime follows the DINOv2-validated path: `flags=0`, explicit input/output memory binding, a model-lifetime dataunit, cache synchronization, and output re-acquisition after postprocess.

### 6.2 Python demo

The Python entry point calls `libbsnnrt.so` through ctypes and does not require a pybsnn wheel:

```bash
cd ./sesamex-nx7-dinov3
python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

### 6.3 Pure inference FPS

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

## 7. Visual example

The C++ and Python entries save `patch_feature.jpg` and `cls_feature.jpg`.

| | File |
|---|---|
| C++ patch feature image | `test_data/cpp/patch_feature.jpg` |
| C++ CLS channel image | `test_data/cpp/cls_feature.jpg` |
| Complete C++ board result | `test_data/cpp/` |
| Complete Python board result | `test_data/python/` |

- Patch feature image: 16×16 patch cosine similarity to the center patch, enlarged to 256×256.
- CLS feature image: 384 channels arranged as a 16×24 grid; it has no spatial image meaning.

## 8. Validation standard

Available evidence covers the compiler golden benchmark and one real-image CPU FP32 / ONNX CPU / board FP16 token comparison. C/Python input and both token outputs are byte-identical.

For flattened outputs:

`cosine = (a·b) / (‖a‖₂ · ‖b‖₂)`

`MAE = (1/N) Σ |xᵢ − yᵢ|`

- The saved `input_fp16.bin` is the common comparison input.
- No task-level acceptance threshold was provided; token cosine is not a classification, detection, or segmentation accuracy.

| Model/output | Tensor shape | CPU FP32 vs board cosine | MAE | Max abs error | Result |
|---|---|---:|---:|---:|---|
| `dinov3_vits16_256_static_b1` / CLS | `[1,384]` | 0.998578015 | 0.019687209 | 0.076470017 | one real image recorded |
| `dinov3_vits16_256_static_b1` / Patch | `[1,256,384]` | 0.999050403 | 0.014640929 | 0.182282507 | one real image recorded |

Detailed results are in [benchmarks/a2000l/dinov3.md](./benchmarks/a2000l/dinov3.md) and [evaluator/README_en.md](./evaluator/README_en.md).

## 9. License

- Follow the upstream DINOv3 `source/LICENSE.md` and the weight distribution terms.
