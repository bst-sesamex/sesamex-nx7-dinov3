简体中文 | [English](./README.md)

# benchmarks — Board FPS

> Official `bsnn-sampbench` board FPS record for DINOv3 ViT-S/16 on NX-7100-D032-L.

## Results

| Model | FPS |
|---|---:|
| `dinov3_vits16_256_static_b1` | **48.11** |

See [a2000l/dinov3_en.md](./a2000l/dinov3_en.md) for conditions and the detailed record.

## Reproduce

The model package is stored at:

```text
./sesamex-nx7-dinov3/model/a2000l/dinov3_vits16_256_static_b1.tgz
```

After extraction on the board:

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

> Conditions: batch 1, parallel frame 4, warmup 1, `compare=1`, runtime v1.5.7. This is model benchmark FPS, not real-image end-to-end FPS. See [../runtime_envs_en.md](../runtime_envs_en.md).
