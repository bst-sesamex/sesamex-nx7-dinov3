简体中文 | [English](./use.md)

# use — Directory guide

1. `model/`
   - NX-7100-D032-L BSTNNX FP16 deployment package; extract `model/a2000l/dinov3_vits16_256_static_b1.tgz` before board execution
2. `runtime/`
   - On-board deployment: `runtime/cpp/source/` is the C++ demo, and `runtime/python/source/` is the Python demo calling `libbsnnrt.so` through ctypes
3. `conversion/`
   - Model conversion: weight/ONNX assets, opset-17 export result, and NX-7100-D032-L FP16 compilation command
4. `evaluator/`
   - CPU FP32, ONNX Runtime CPU and board FP16 comparison using MAE, RMSE, max absolute error and cosine similarity
5. `benchmarks/`
   - Official `bsnn-sampbench` golden-input record and FPS reproduction method
6. `test_data/`
   - Test input, model output and board runtime result notes
7. `tools/`
   - Export, compile, build, package and CPU/board comparison command index
