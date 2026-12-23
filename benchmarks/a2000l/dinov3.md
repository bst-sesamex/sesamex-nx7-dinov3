简体中文 | [English](./dinov3_en.md)

# DINOv3 ViT-S/16 — NX-7100-D032-L benchmark

| 项目 | 结果 |
|---|---|
| task | 自监督视觉特征 backbone；无下游任务 head |
| chip | NX-7100-D032-L（用户板日志标注） |
| precision | FP16 |
| input | `[1,3,256,256]`；官方 benchmark 使用模型包 golden 输入 |
| metric | model FPS / SYSTEM FPS；另有两路输出 bit-exact golden 检查 |
| tool | `/userdata/bsnn/app/bsnn-sampbench` |
| iterations | 3 帧 bit-match；100 帧性能日志 |
| runtime | v1.5.7；kernel `bstnpu-v1.1.4`；firmware `master-v1.3.3` |

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `dinov3_vits16_256_static_b1`，100 帧 model FPS | **48.11** |
| `dinov3_vits16_256_static_b1`，100 帧 SYSTEM FPS | **48.08** |

100 帧日志配置为 batch 1、parallel frame 4、warmup 1、`compare=1`、save output 0。平均 model `run` 时间为 20.784 ms/frame。

## Bit-exact 检查

3 帧 golden 输入测试报告 `business success and bit-exact match`。CLS 和 patch 两路板端落盘输出均与对应编译包 golden 逐字节一致：

```text
linear_out_tid0.bin  -> cls_token
linear_out_tid1.bin  -> patch_tokens
```

## 复现

模型包解压后，在板端运行：

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

真实图片 C++/Python App 测试不使用 golden 输入，单独按以下命令运行：

```bash
./runtime/cpp/source/dinov3_app \
  model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  <image.jpg> \
  <new_output_dir>

python3 runtime/python/source/dinov3_app.py \
  --model model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  --image <image.jpg> \
  --output <new_output_dir>
```

> 真实图片 App 结果和 CPU FP32 对比见 [../../evaluator/README.md](../../evaluator/README.md)；环境见 [../../runtime_envs.md](../../runtime_envs.md)，资产索引见 [../../manifest.yaml](../../manifest.yaml)。
