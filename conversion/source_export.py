#!/usr/bin/env python3
"""Export the local timm DINOv3 checkpoint and validate both ONNX outputs."""
import argparse
import collections
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify
from safetensors.torch import load_file
import timm
import torch
from torch import nn


class Features(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        tokens = self.model.forward_features(images)
        return tokens[:, 0], tokens[:, 5:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20261215)
    torch.set_num_threads(4)
    print('torch', torch.__version__, 'timm', timm.__version__, timm.__file__)
    print('onnx', onnx.__version__, 'onnxruntime', ort.__version__)
    model = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0)
    print('weight loading:', model.load_state_dict(load_file(str(args.weights)), strict=True))
    model.eval()
    wrapper = Features(model).eval()
    images = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        reference = wrapper(images)
        torch.onnx.export(wrapper, images, str(args.output), opset_version=17,
                          input_names=['images'], output_names=['cls_token', 'patch_tokens'],
                          do_constant_folding=True, dynamo=False)
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    graph, ok = simplify(graph)
    if not ok:
        raise RuntimeError('onnxsim validation failed')
    onnx.save(graph, str(args.output))
    onnx.checker.check_model(graph)
    print('operators:', sorted(collections.Counter(n.op_type for n in graph.graph.node).items()))
    session = ort.InferenceSession(str(args.output), providers=['CPUExecutionProvider'])
    actual = session.run(None, {'images': images.numpy()})
    for name, ref, got in zip(['cls_token', 'patch_tokens'], reference, actual):
        delta = np.abs(ref.numpy() - got)
        print(f'{name}: shape={got.shape} dtype={got.dtype} max_abs={delta.max():.9g} mean_abs={delta.mean():.9g}')
        if not np.isfinite(got).all() or delta.max() > 1e-3:
            raise RuntimeError(f'{name}: ONNX Runtime comparison failed')
    print('PyTorch vs ONNX Runtime: PASS (max_abs <= 1e-3)')


if __name__ == '__main__':
    main()
