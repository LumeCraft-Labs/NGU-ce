# CUDA 验证交接

本工程已在一台没有 CUDA 的机器上完成实现和 CPU 验证。只有在 CUDA 机器完成本文流程后，才可以将 CUDA 结果标记为通过。

## 需要复制的输入

复制完整的目录，并保持以下结构：

```text
NGU-ce/
  pyproject.toml
  uv.lock
  src/
  models/
  weights/fp32/manifest.json
  weights/fp32/<model-id>/*.f32le
  tools/verify_cuda.py
```

`weights/` 因包含用户本地提取的参数而被 Git 忽略。如果未复制该目录，也可以在 CUDA 机器上从精确匹配的 madVR 0.92.17 `madVR64.ax` 重新提取：

```powershell
uv run python tools/extract_fp32_weights.py `
  C:\path\to\madVR64.ax `
  --quality all
```

`--quality all` 会生成 `low`、`medium`、`high`、`very_high` 全部 72 个模型。不需要 FP16 权重档；CUDA FP16 由 PyTorch `half()` 原生转换得到。

## 环境

1. 使用 64 位 Windows 或 Linux，并安装与目标 PyTorch CUDA wheel 兼容的 NVIDIA 驱动。
2. 安装 `uv`。
3. 先运行 `uv sync`，再将 `torch` 替换为与目标 CUDA 运行时匹配的官方 wheel：

   ```powershell
   uv sync
   uv pip install --reinstall torch --index-url <PyTorch官方CUDA轮子索引>
   ```

   `<PyTorch官方CUDA轮子索引>` 必须与该机器的 CUDA 运行时和所选 PyTorch 版本匹配。安装后禁止 uv 重新同步本地 wheel，直接检查：

   ```powershell
   uv run --no-sync python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
   ```

   再确认加载的是 CUDA 版 torch：

   ```powershell
   uv run --no-sync python -c "import torch; print(torch.__file__); print(torch.cuda.get_device_name(0))"
   ```

   `torch.cuda.is_available()` 必须输出 `True`；如果输出 `False`，不要继续。

## 执行全部 72 个模型的参考验证

```powershell
uv run --no-sync python tools/verify_cuda.py `
  --weights-root weights/fp32 `
  --precision both `
  --require-cuda `
  --report handoff/artifacts/cuda-report.json
```

脚本默认验证全部 72 个原生 2× 模型：

- `low`、`medium`、`high`、`very_high` 各 18 个
- 每个质量档包含 `aa`、`soft`、`standard`
- 每个质量档包含 `sharp` option 0 到 14
- CUDA FP32 与严格 CPU FP32 参考值对比
- CUDA PyTorch 原生 FP16 与“相同 FP16 量化输入”的 CPU FP32 参考值对比

只做单质量档快速检查时，可以显式传入 `--quality`：

```powershell
uv run --no-sync python tools/verify_cuda.py `
  --weights-root weights/fp32 `
  --quality very_high `
  --precision both `
  --require-cuda
```

`--quality` 可选 `all`、`low`、`medium`、`high`、`very_high`，默认是 `all`。

通过阈值：

| 项目 | 绝对容差 | 相对容差 |
| --- | ---: | ---: |
| CUDA FP32 | 2e-5 | 2e-5 |
| CUDA PyTorch FP16 | 3e-3 | 3e-3 |

所有输出还必须是有限值，且形状必须为 `(batch, 1, 2*height, 2*width)` 。

## ONNX 交叉验证

创建项目 pth checkpoint，并同时导出两种 ONNX 精度：

```powershell
uv run ngu-pytorch checkpoint `
  --weights-root weights/fp32 `
  --mode sharp `
  --quality very_high `
  --option 14

uv run python tools/export_pth_to_onnx.py `
  outputs/NGU_ce_Sharp_opt14_vhigh_x2.pth `
  --precision both
```

导出脚本会校验 batch、height、width 和输出空间维度均为动态轴。  
若交接机器额外运行 ONNX Runtime CUDA，结果必须单独注明，不得混入本工程本机 CPU 证明。  
默认导出的文件名为 `<PTH 基名>_fp32_op18.onnx` 或 `<PTH 基名>_fp16_op18.onnx`，默认 ONNX opset 为 18。

## 回传产物

不提交私有权重，但请回传：

- `handoff/artifacts/cuda-report.json`
- 验证命令的标准输出和标准错误
- GPU 型号、驱动版本、`torch.__version__` 和 `torch.version.cuda`
- 若失败，附 traceback、模型 id 和对应精度

报告最终 `status` 必须为 `passed`，并确认 `selection.model_count` 与 `verified_model_count` 对于默认执行都等于 72。
`skipped_no_cuda` 只允许出现在原始无 CUDA 机器上，不构成 CUDA 验证结果。

