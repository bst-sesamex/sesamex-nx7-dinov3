#!/usr/bin/env python3
"""Compare local FP32 PyTorch and ONNX CPU with uploaded FP16 board outputs."""
import argparse
import collections
import hashlib
import json
import platform
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.torch import load_file
import torch


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def weight_types(path):
    with path.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
    tensors = [v for k, v in header.items() if k != '__metadata__']
    return dict(collections.Counter(t['dtype'] for t in tensors)), sum(np.prod(t['shape'], dtype=np.int64).item() for t in tensors)


def scores(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Mismatched shapes or non-finite output')
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError('Cosine undefined for zero-norm output')
    diff = a - b
    return {'cosine_similarity': float(np.dot(a, b) / denominator),
            'mae': float(np.mean(np.abs(diff))),
            'rmse': float(np.sqrt(np.mean(diff * diff))),
            'max_abs_error': float(np.max(np.abs(diff)))}


def main():
    ap = argparse.ArgumentParser()
    for name in ('weights', 'onnx', 'input', 'cls-board', 'patch-board', 'timm-source', 'output-dir'):
        ap.add_argument('--' + name, type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.timm_source.resolve()))
    import timm
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_file = args.output_dir / 'results.json'
    if result_file.exists():
        raise FileExistsError(f'Refusing to overwrite {result_file}')
    types, elements = weight_types(args.weights)
    if set(types) != {'F32'}:
        raise ValueError(f'Expected all F32 weights, got {types}')
    input_fp16 = np.fromfile(args.input, dtype='<f2')
    if input_fp16.size != 1 * 3 * 256 * 256:
        raise ValueError('Wrong input size')
    x = input_fp16.astype(np.float32).reshape(1, 3, 256, 256)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite input')
    boards = [np.fromfile(args.cls_board, dtype='<f2').astype(np.float32).reshape(1, 384),
              np.fromfile(args.patch_board, dtype='<f2').astype(np.float32).reshape(1, 256, 384)]
    torch.set_num_threads(4)
    model = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0)
    load_result = model.load_state_dict(load_file(str(args.weights), device='cpu'), strict=True)
    model.to(device='cpu', dtype=torch.float32).eval()
    with torch.inference_mode():
        tokens = model.forward_features(torch.from_numpy(x))
        refs = [tokens[:, 0].numpy(), tokens[:, 5:].numpy()]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=['CPUExecutionProvider'])
    if [o.name for o in session.get_outputs()] != ['cls_token', 'patch_tokens']:
        raise ValueError('Unexpected ONNX output names or order')
    outs = session.run(['cls_token', 'patch_tokens'], {'images': x})
    onnx_model = onnx.load(str(args.onnx), load_external_data=False)
    types_onnx = dict(collections.Counter(onnx.TensorProto.DataType.Name(t.data_type) for t in onnx_model.graph.initializer))
    paths = {'weights': args.weights, 'onnx': args.onnx, 'board_input': args.input,
             'cls_board': args.cls_board, 'patch_board': args.patch_board}
    result = {'environment': {'python': sys.version, 'platform': platform.platform(),
                              'torch': torch.__version__, 'timm': timm.__version__,
                              'timm_path': timm.__file__, 'onnx': onnx.__version__,
                              'onnxruntime': ort.__version__, 'providers': session.get_providers(),
                              'numpy': np.__version__, 'threads': 4},
              'weights': {'dtype_counts': types, 'elements': elements, 'load_result': str(load_result)},
              'onnx_initializer_types': types_onnx,
              'sha256': {k: sha256(v) for k, v in paths.items()},
              'input': {'file_dtype': 'little-endian float16', 'cpu_dtype': 'float32',
                        'shape': list(x.shape), 'min': float(x.min()), 'max': float(x.max())},
              'outputs': {}}
    for name, ref, out, board in zip(('cls_token', 'patch_tokens'), refs, outs, boards):
        if ref.shape != out.shape or ref.shape != board.shape:
            raise ValueError('shape mismatch')
        result['outputs'][name] = {'shape': list(ref.shape), 'torch_vs_board': scores(ref, board),
                                   'onnx_vs_board': scores(out, board), 'torch_vs_onnx': scores(ref, out),
                                   'torch_onnx_exact_equal': bool(np.array_equal(ref, out))}
        np.save(args.output_dir / f'{name}_torch_fp32.npy', ref)
        np.save(args.output_dir / f'{name}_onnx_fp32.npy', out)
    result_file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
