简体中文 | [English](./README_en.md)

# benchmarks — 板端 FPS 实测

> DINOv3 ViT-S/16 在 NX-7100-D032-L 上的官方 `bsnn-sampbench` 板端 FPS 实测。

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `dinov3_vits16_256_static_b1` | **48.11** |

详细测试条件和逐模型记录见 [a2000l/dinov3.md](./a2000l/dinov3.md)。

## 复现

模型包位于：

```text
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1.tgz
```

板端解压后运行：

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

> 记录条件：batch 1、parallel frame 4、warmup 1、`compare=1`、runtime v1.5.7。该 FPS 来自模型 benchmark，不包含真实图片读图、预处理和下游后处理。环境见 [../runtime_envs.md](../runtime_envs.md)。
