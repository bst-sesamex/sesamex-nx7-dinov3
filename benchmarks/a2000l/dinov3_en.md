简体中文 | [English](./dinov3.md)

# DINOv3 ViT-S/16 — NX-7100-D032-L benchmark

| Item | Value |
|---|---|
| task | self-supervised visual feature backbone; no downstream task head |
| chip | NX-7100-D032-L, as identified by the user-board logs |
| precision | FP16 |
| input | `[1,3,256,256]`, model-package golden input |
| metric | model FPS / SYSTEM FPS and two-output bit-exact golden check |
| tool | `/userdata/bsnn/app/bsnn-sampbench` |
| iterations | 100-frame performance record; 3-frame bit-match record |
| runtime | v1.5.7; kernel `bstnpu-v1.1.4`; firmware `master-v1.3.3` |

## Results

| Model | FPS |
|---|---:|
| `dinov3_vits16_256_static_b1`, 100-frame model FPS | **48.11** |
| `dinov3_vits16_256_static_b1`, 100-frame SYSTEM FPS | **48.08** |

The 100-frame log used batch 1, parallel frame 4, warmup 1, `compare=1`, and save output 0. Average model run time was 20.784 ms/frame.

## Bit-exact check

The 3-frame golden-input run reported `business success and bit-exact match`. Both board outputs matched their compiled-package golden files byte-for-byte:

```text
linear_out_tid0.bin  -> cls_token
linear_out_tid1.bin  -> patch_tokens
```

## Reproduce

After extracting the model package on the board:

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/dinov3_vits16_256_static_b1/dinov3_vits16_256_static_b1/metadata.bin \
  -l 100 -p
```

The real-image App test is separate from the golden benchmark:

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

> Real-image App results and CPU FP32 comparison: [../../evaluator/README_en.md](../../evaluator/README_en.md). Environment: [../../runtime_envs_en.md](../../runtime_envs_en.md). Asset index: [../../manifest.yaml](../../manifest.yaml).
