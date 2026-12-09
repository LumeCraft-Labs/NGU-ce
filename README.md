# NGU-ce PyTorch

这是 madVR NGU 2× 单通道 luma 的社区 PyTorch 实现。

工程本身不包含 NGU 权重。请从本地的 madVR 0.92.17 `madVR64.ax` 中提取 FP32 参考权重：

```powershell
### powershell
uv sync
uv run python tools/extract_fp32_weights.py C:\path\to\madVR64.ax
```

提取工具默认只提取 `quality=very_high`，共 18 个模型；  
传入 `--quality all` 可提取 72 个 FP32 的 2× 模型。 `low`、 `medium`、 `high`、 `very_high`，每档均包含 `aa`、 `soft`、 `standard` 以及 15 个 `sharp` option。

## pth checkpoint

生成包含模型元数据和 FP32 state dict 的安全 checkpoint：

```powershell
uv run ngu-pytorch checkpoint `
  --weights-root weights/fp32 `
  --mode sharp `
  --quality very_high `
  --option 0

uv run ngu-pytorch inspect outputs/NGU_ce_Sharp_opt0_vhigh_x2.pth
```

模型选择参数为 `--mode`、`--quality` 和 `--option`。例如：

```powershell
uv run ngu-pytorch checkpoint `
  --weights-root weights/fp32 `
  --mode sharp `
  --quality very_high `
  --option 14
```

本工程生成的 checkpoint 仅包含可通过 `weights_only=True` 安全加载的张量和普通元数据；加载器不会反序列化任意 `nn.Module` 对象。

## pth 转 ONNX

默认导出动态 batch/height/width 图，可输出 FP32、PyTorch 原生 FP16 或同时导出两者：

```powershell
uv run python tools/export_pth_to_onnx.py `
  outputs/NGU_ce_Sharp_opt14_vhigh_x2.pth `
  --precision both `
  --sim
```

如需固定输入尺寸，增加 `--fixed`。H/W 不指定时固定为 FHD：

```powershell
uv run python tools/export_pth_to_onnx.py `
  outputs/NGU_ce_Sharp_opt14_vhigh_x2.pth `
  --precision fp16 `
  --fixed
```

以上命令固定输入为 `1x1x1080x1920`，输出为 `1x1x2160x3840`。也可覆盖为其他固定尺寸：

```powershell
uv run python tools/export_pth_to_onnx.py `
  outputs/NGU_ce_Sharp_opt14_vhigh_x2.pth `
  --precision fp16 `
  --fixed `
  --batch 1 `
  --height 720 `
  --width 1280
```

固定图没有动态轴，只接受导出时指定的 batch、height、width；若要支持任意尺寸，请使用默认动态模式。  
若要同时保留两种图，需通过 `--output` 使用不同前缀。

输出文件为：

- `outputs/NGU_ce_Sharp_opt14_vhigh_x2_fp32_op18.onnx`
- `outputs/NGU_ce_Sharp_opt14_vhigh_x2_fp16_op18.onnx`

传入 `--sim` 会使用 onnxsim 简化图。

完整的准备、单模型导出、批量导出及常见问题见 [用户手册](用户手册.md)。

<details>

## 验证

```powershell
uv run pytest
```

测试覆盖：

- 72 个 FP32 模型全部加载并完成有限值前向
- 严格路径与向量化 CPU 路径对比
- 72 个模型与 NGU-ce 原生 CPU FP32 参考输出的固定黄金向量逐 bit 对比（每个质量档 18 个）
- AA 原生相位逐元素保持
- 权重路径、大小和 SHA-256 校验
- pth 往返加载
- FP32/FP16 动态 ONNX 结构及多尺寸运行
- 固定 FHD 默认尺寸、输入/输出固定 shape 及固定图运行校验
- `--sim` 对 AA/残差图的 onnxsim 节点缩减、尺寸模式与简化前后语义对比
- 本机无 CUDA 时的明确跳过行为
- LF 与源码独立性检查

在 CUDA 机器上完成 72 个模型的 FP32/FP16 复验时，可运行：

```powershell
uv run --no-sync python tests/verify_cuda.py `
  --weights-root weights/fp32 `
  --quality all `
  --precision both `
  --require-cuda
```

默认报告写入 `artifacts/cuda-report.json`。使用 `--quality` 可仅验证单个质量档。

## 范围与对齐约定

- 只实现 2× luma
- 输入格式为 `NCHW`，每帧一个浮点通道
- 参考验证在 CPU 上使用 FP32
- `low/medium/high/very_high` 的 72 个 FP32 的 2× 模型已验证
- 保留负值和扩展动态范围，不裁剪到 `[0, 1]`
- AA 保持原始角点对齐（corner-aligned）及原生相位输出
- 不包含 4× 图、Chroma 变体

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

</details>

