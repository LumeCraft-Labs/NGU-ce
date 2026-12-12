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

pth 导出 mpv `gpu-next` shader 的方法见 [mpv GLSL 指南](docs/mpv.md)。  
从零训练新模型的两阶段训练见 [训练指南](docs/training_from_scratch.md)。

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
模型的输入、结构、模式、质量档与权重来源见 [网络说明](docs/network.md)。

输入/输出 shape、dtype 和动态轴约定见 [ONNX 模型约定](docs/onnx.md)。  
PyTorch API 、验证步骤、CUDA 复验、范围与约定见 [开发与参考](docs/development.md)。

