# ONNX 模型约定

- 输入名： `luma`
- 输出名： `upscaled_luma`
- 输入形状： `(batch, 1, height, width)`
- 输出形状： `(batch, 1, 2 * height, 2 * width)`
- 动态模式下 `batch`、 `height`、 `width` 是动态轴
- 固定模式下所有输入维度和输出维度均为固定整数；默认输入为 1080×1920
- FP16 模型的输入和输出 dtype 均为 `FLOAT16`
- 默认 opset：18
- 只包含单通道 luma 路径，不包含色度或 4× 图

## 图像推理示例

推理运行时按平台三选一安装，不要同时启用多个：

| extra | 运行时 | 适用平台 | 可用 provider |
|---|---|---|---|
| `infer` | `onnxruntime` CPU 版 | 跨平台、无需独显 | CPU |
| `infer-dml` | `onnxruntime-directml` | Windows、DirectX 12 GPU | DML + CPU |
| `infer-cuda` | `onnxruntime-gpu` | Windows/Linux + NVIDIA CUDA | CUDA + CPU |

CPU 通用环境：

```powershell
### powershell 7
uv sync --extra infer
```

Windows DirectML：

```powershell
uv sync --extra infer-dml
```

NVIDIA CUDA：

```powershell
uv sync --extra infer-cuda
```

`infer` 没有 CUDA provider；Windows 上有 DirectML 设备时才应选择 `infer-dml`。DML 不覆盖 macOS/Linux，因此跨平台通用选项仍是 CPU 版 `infer`。

运行单张图片推理：

```powershell
uv run python tools/infer_onnx_img.py `
  outputs/NGU_ce_Sharp_vhigh_x2_fp16_op18.onnx `
  input.png
```

示例脚本只处理 BT.709 luma；U/V 与 alpha 使用 bilinear 一次放大到输出尺寸，然后与模型输出的 Y 重组。

批量模式：

```powershell
uv run python tools/infer_onnx_img.py `
  outputs/NGU_ce_Sharp_vhigh_x2_fp16_op18.onnx `
  input-images `
  --output output-images
```
