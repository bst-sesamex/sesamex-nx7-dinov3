#!/usr/bin/env python3
"""DINOv3 ViT-S/16 single-JPEG demo using the BSNN runtime directly."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import BSNNModel, BSNN_TENSOR_FP16, BSNN_TENSOR_NCHW

IMAGE_SIZE = 256
PATCH_GRID = 16
PATCH_COUNT = PATCH_GRID * PATCH_GRID
FEATURE_DIM = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000.0


def preprocess_jpeg(path):
    start = time.perf_counter()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    read_ms = elapsed_ms(start)
    if image is None:
        raise RuntimeError(f"cannot read JPG: {path}")

    start = time.perf_counter()
    height, width = image.shape[:2]
    side = min(height, width)
    crop_x = (width - side) // 2
    crop_y = (height - side) // 2
    crop = image[crop_y:crop_y + side, crop_x:crop_x + side].copy()
    resized = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(
        ((rgb - MEAN) / STD).transpose(2, 0, 1)[None], dtype=np.float16)
    geometry = {
        "source_width": int(width), "source_height": int(height),
        "crop_x": int(crop_x), "crop_y": int(crop_y), "crop_size": int(side),
    }
    return image, crop, tensor, read_ms, elapsed_ms(start), geometry


def find_output(model, name, expected_size):
    for index, attr in enumerate(model.out_attrs):
        if attr.name == name:
            if attr.size != expected_size or attr.dtype != BSNN_TENSOR_FP16:
                raise RuntimeError(f"{name} tensor contract mismatch: {attr}")
            return index
    raise RuntimeError(f"missing output tensor: {name}")


def validate_model(model):
    if model.n_inputs != 1 or model.n_outputs != 2:
        raise RuntimeError(f"expected 1 input/2 outputs, got {model.n_inputs}/{model.n_outputs}")
    inp = model.in_attrs[0]
    if (inp.size != 3 * IMAGE_SIZE * IMAGE_SIZE * 2 or
            inp.dtype != BSNN_TENSOR_FP16 or inp.dorder != BSNN_TENSOR_NCHW or
            inp.dims != [1, 3, IMAGE_SIZE, IMAGE_SIZE]):
        raise RuntimeError(f"input tensor contract mismatch: {inp}")
    return (find_output(model, "cls_token", FEATURE_DIM * 2),
            find_output(model, "patch_tokens", PATCH_COUNT * FEATURE_DIM * 2))


def feature_images(cls, patch):
    patch = np.asarray(patch, dtype=np.float32).reshape(PATCH_COUNT, FEATURE_DIM)
    cls = np.asarray(cls, dtype=np.float32).reshape(FEATURE_DIM)
    if not np.isfinite(patch).all() or not np.isfinite(cls).all():
        raise ValueError("feature output contains NaN/Inf")
    reference = patch[(PATCH_GRID // 2) * PATCH_GRID + PATCH_GRID // 2]
    norms = np.linalg.norm(patch, axis=1)
    reference_norm = float(np.linalg.norm(reference))
    if reference_norm <= 1e-12 or np.any(norms <= 1e-12):
        raise ValueError("zero-norm patch token")
    cosine = np.clip((patch @ reference) / (norms * reference_norm), -1.0, 1.0)
    patch_small = np.rint((cosine.reshape(PATCH_GRID, PATCH_GRID) + 1.0) * 127.5).astype(np.uint8)
    cls_small = np.rint((np.clip(cls.reshape(16, 24), -2.0, 2.0) + 2.0) * 63.75).astype(np.uint8)
    return (
        cv2.resize(patch_small, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST),
        cv2.resize(cls_small, (384, 256), interpolation=cv2.INTER_NEAREST),
    )


def result_panel(source, patch_image, cls_image, timing):
    canvas = np.full((700, 1600, 3), 24, dtype=np.uint8)

    def place(image, x, y, width, height):
        ratio = min(width / image.shape[1], height / image.shape[0])
        resized = cv2.resize(image, (
            max(1, int(image.shape[1] * ratio)),
            max(1, int(image.shape[0] * ratio)),
        ))
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized

    place(source, 20, 50, 500, 500)
    place(patch_image, 550, 50, 500, 500)
    place(cls_image, 1080, 50, 480, 320)
    cv2.putText(canvas, "original JPG", (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    cv2.putText(canvas, "patch cosine map", (550, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    cv2.putText(canvas, "CLS channel map", (1080, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    y = 440
    for key in ("read_ms", "preprocess_ms", "inference_ms", "visualization_ms",
                "save_ms", "frame_total_ms"):
        cv2.putText(canvas, f"{key}: {timing[key]:.3f} ms", (1080, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
        y += 38
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--image", required=True, help="input JPG")
    parser.add_argument("-m", "--model", required=True, help="model directory or metadata.bin")
    parser.add_argument("-o", "--output", required=True, help="new output directory")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=False)
    frame_start = time.perf_counter()

    init_start = time.perf_counter()
    with BSNNModel(args.model) as model:
        model_init_ms = elapsed_ms(init_start)
        cls_index, patch_index = validate_model(model)
        for attr in model.in_attrs:
            print(f"[dinov3] input  {attr}")
        for attr in model.out_attrs:
            print(f"[dinov3] output {attr}")

        source, crop, tensor, read_ms, preprocess_ms, geometry = preprocess_jpeg(args.image)
        infer_start = time.perf_counter()
        outputs = model.inference([tensor.tobytes()])
        inference_ms = elapsed_ms(infer_start)
        run_wait_ms = model.last_infer_ms

    cls = np.frombuffer(outputs[cls_index], dtype=np.float16).reshape(1, FEATURE_DIM).copy()
    patch = np.frombuffer(outputs[patch_index], dtype=np.float16).reshape(
        1, PATCH_COUNT, FEATURE_DIM).copy()
    visualization_start = time.perf_counter()
    patch_image, cls_image = feature_images(cls, patch)
    visualization_ms = elapsed_ms(visualization_start)

    save_start = time.perf_counter()
    for name, image in (
        ("input_original.jpg", source), ("input_crop.jpg", crop),
        ("patch_feature.jpg", patch_image), ("cls_feature.jpg", cls_image),
    ):
        if not cv2.imwrite(str(output / name), image):
            raise RuntimeError(f"cannot save {name}")
    tensor.astype("<f2", copy=False).tofile(output / "input_fp16.bin")
    cls.astype("<f2", copy=False).tofile(output / "cls_fp16.bin")
    patch.astype("<f2", copy=False).tofile(output / "patch_fp16.bin")
    base_save_ms = elapsed_ms(save_start)

    timing = {
        **geometry,
        "read_ms": read_ms,
        "preprocess_ms": preprocess_ms,
        "inference_ms": inference_ms,
        "bsnn_run_wait_ms": run_wait_ms,
        "visualization_ms": visualization_ms,
        "save_ms": base_save_ms,
        "model_init_ms": model_init_ms,
        "frame_total_ms": 0.0,
        "input_shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
        "input_dtype": "float16",
        "output_shapes": {
            "cls_token": [1, FEATURE_DIM],
            "patch_tokens": [1, PATCH_COUNT, FEATURE_DIM],
        },
        "patch_visualization": "16x16 patch cosine similarity to center patch; mapped [-1,1] to [0,255]",
        "cls_visualization": "384 channels in 16x24 grid; clipped [-2,2] to [0,255]",
    }
    timing["frame_total_ms"] = elapsed_ms(frame_start)
    panel = result_panel(source, patch_image, cls_image, timing)
    panel_start = time.perf_counter()
    if not cv2.imwrite(str(output / "result_panel.jpg"), panel):
        raise RuntimeError("cannot save result_panel.jpg")
    timing["panel_write_ms"] = elapsed_ms(panel_start)
    timing["save_ms"] = base_save_ms + timing["panel_write_ms"]
    timing["frame_total_ms"] = elapsed_ms(frame_start)
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")

    print(json.dumps(timing, indent=2))
    print(f"-> lite engine inference FPS: {1000.0 / run_wait_ms:.2f}")
    print(f"-> bsnn model inference time : {run_wait_ms:.3f} ms")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
