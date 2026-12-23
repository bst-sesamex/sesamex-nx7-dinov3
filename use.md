English | [简体中文](./use.md)

# use — 目录说明

1. `model/`
   - NX-7100-D032-L BSTNNX FP16 编译部署包；模型包位于 `model/a2000l/`，使用前解压 `dinov3_vits16_256_static_b1.tgz`
2. `runtime/`
   - 板端部署入口：`runtime/cpp/source/` 为 C++ demo，`runtime/python/source/` 为 ctypes 直调 `libbsnnrt.so` 的 Python demo
3. `conversion/`
   - 模型转换：权重/ONNX 资产、opset 17 导出结果和 NX-7100-D032-L FP16 编译命令
4. `evaluator/`
   - 原始 FP32、ONNX Runtime CPU 与板端 FP16 输出的 MAE、RMSE、max absolute error 和余弦相似度对比
5. `benchmarks/`
   - 板端 `bsnn-sampbench` golden 输入记录与 FPS 复现方法
6. `test_data/`
   - 测试输入、模型输出和板端运行结果说明
7. `tools/`
   - 导出、编译、构建、打包和 CPU/板端对比工具索引
