# PyTorch API 、验证与范围

## PyTorch API

```python
import torch

from ngu_pytorch import NGU2x

model = NGU2x.from_weights(
    "weights/fp32",
    mode="sharp",
    quality="very_high",
    option=14,
).eval()

luma = torch.rand(1, 1, 1080, 1920, dtype=torch.float32)
with torch.inference_mode():
    upscaled = model(luma)

assert upscaled.shape == (1, 1, 2160, 3840)
```

输入张量与模型 dtype 必须一致。参考 checkpoint 只使用 FP32。
`model.strict_forward(luma)` 是严格串行路径，会按照审计后的 CPU 累加顺序计算，只适合小尺寸 CPU 张量或验证用途；
`model(luma)` 是正常的向量化 PyTorch 路径，只可能存在后端浮点执行顺序造成的舍入误差。

## 验证

运行完整测试：

```powershell
uv run pytest
```

测试覆盖：

- 72 个 FP32 模型全部加载并完成有限值前向
- 严格路径与向量化 CPU 路径对比
- 72 个模型与 NGU-ce 原生 CPU FP32 参考输出的固定黄金向量逐 bit 对比
- AA 原生相位逐元素保持
- 权重路径、大小和 SHA-256 校验
- pth 往返加载
- FP32/FP16 动态 ONNX 结构及多尺寸运行
- 固定 FHD 默认尺寸、输入/输出固定 shape 及固定图运行校验
- `--sim` 对 AA/残差图的节点缩减、尺寸模式与简化前后语义对比
- pth 到 mpv GLSL 的参数映射、FP16 舍入、pass 调度与覆盖保护
- 本机无 CUDA 时的明确跳过行为
- 蒸馏学生可训练、梯度有限、checkpoint 往返与全数据集覆盖
- 从零训练 Stage 1/2、退化、EMA、resume、任意数据集完整覆盖与无教师来源
- Sharpen fine-tune 的 residual、Laplacian、edge slope 与 ringing 约束
- LF 与源码独立性检查

在 CUDA 机器上完成全部 72 个模型的 FP32/FP16 复验：

```powershell
uv run --no-sync python tests/verify_cuda.py `
  --weights-root weights/fp32 `
  --quality all `
  --precision both `
  --require-cuda
```

该命令验证 `low/medium/high/very_high` 共 72 个模型。
默认报告写入 `artifacts/cuda-report.json`；需要快速检查时，可将 `--quality all` 改为单个质量档。

## 范围与对齐约定

- 只实现 2× luma
- 输入格式为 `NCHW`，每帧一个浮点通道
- 参考验证在 CPU 上使用 FP32
- `low/medium/high/very_high` 的 72 个 FP32 2× 模型均可验证
- 保留负值和扩展动态范围，不裁剪到 `[0, 1]`
- AA 保持原始角点对齐（corner-aligned）及原生相位输出
- 不包含 4× 图、Chroma 变体

