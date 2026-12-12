# NGU-ce 从零训练新模型

本流程只按已审计模型目录构造 `sharp_2x_very_high` 的张量形状；  
不读取 `weights/fp32`、原始 madVR 权重、已有教师 pth 或教师输出。  
训练生成的 checkpoint 报告中 `teacher_used` 须为 `false`。

## 准备

训练依赖位于 `train` optional dependency 中：

```powershell
### powershell 7
uv sync --extra train
```

如果当前环境已经手工安装了官方 CUDA PyTorch wheel，应避免随后再次普通 `uv sync`；  
需要时只用 `uv pip install torchvision` 补训练依赖。  
Stage 2 第一次运行会下载 torchvision 的默认 VGG19 权重，仅用于冻结 perceptual 特征，不参与 NGU 参数初始化。

训练数据约定：

```text
Your_Datasets/
  HR_png/       # 全部训练 HR PNG，数量不限
  valHR/        # 验证 GT
  valLRbicx2/   # 同名验证 LR
```

## 两阶段 smoke

```powershell
uv run --no-sync python tools/train_from_scratch.py `
  --stage both `
  --smoke `
  --dataset C:\path\to\Your_Datasets\HR_png `
  --validation-hr C:\path\to\Your_Datasets\valHR `
  --validation-lr C:\path\to\Your_Datasets\valLRbicx2
```

`--smoke` 使用 Stage 1 和 Stage 2 各 300 step。训练器会自动延长不足以完整覆盖
全部图片的请求步数；数据集有多少张就覆盖多少张，不依赖固定数据量。
报告必须包含：

- `teacher_used: false`
- `available_png_count == selected_png_count == used_png_count`
- 验证图片数量和训练实际采样次数
- Stage 1/Stage 2 的参数、seed、退化配置与验证历史
- `initial_from` 指向本次 Stage 1 training state

smoke 的目标是验证数据、退化、训练、resume、pth、ONNX 与 mpv GLSL 的完整闭环，不应把 300-step checkpoint 当作最终质量模型。

## 5K 关卡

正式长训建议先运行到 5000 step，而不是直接忽略验证趋势：

```powershell
uv run --no-sync python tools/train_from_scratch.py `
  --stage 1 `
  --stage1-steps 5000 `
  --dataset C:\path\to\Your_Datasets\HR_png `
  --validation-hr C:\path\to\Your_Datasets\valHR `
  --validation-lr C:\path\to\Your_Datasets\valLRbicx2
```

检查 `from_scratch_stage1.json` 的 L1、PSNR 与 SSIM。如果 2K/4K/5K 持续退化，从 state 中保存的 `best_ema` 重建 optimizer 后继续：

```powershell
uv run --no-sync python tools/train_from_scratch.py `
  --stage 1 `
  --initialize-stage1-from outputs/NGU_ce_Sharp_vhigh_x2_from_scratch_stage1.training.pth `
  --stage1-steps 10000 `
  --dataset C:\path\to\Your_Datasets\HR_png `
  --validation-hr C:\path\to\Your_Datasets\valHR `
  --validation-lr C:\path\to\Your_Datasets\valLRbicx2
```

Stage 2 同理可先训练到 5000。
若后续漂移，使用 `--initialize-stage2-from` 从该 state 的 best EMA 重建生成器与判别器 optimizer。最终目标步数仍为 8000。

## Stage 1 与 Stage 2

- Stage 1：随机初始化 NGU、Adam、EMA 0.999、L1 为主并加入小权重梯度 loss。默认学习率为 `2e-5`。
- Stage 2：从本次 Stage 1 的 `best_ema` 初始化，使用 luma→三通道复制的冻结 VGG perceptual loss 与低权重单通道 patch GAN。
  默认 G/D 学习率为 `1e-6/1e-5`；固定验证集长期漂移时可从 Stage 2 的 best EMA 重建 G/D optimizer；
  最终默认使用更保守的 perceptual/GAN 权重 `0.02/0.001`。
- 两阶段均关闭 GT USM。
  温和二阶退化加入 25% 精确 bicubic clean pair，并对 degraded sample 保持 DC 亮度均值，避免长期训练出现系统性亮度漂移。

正式配置保留 10K Stage 1 和 8K Stage 2 默认步数；
需要真正长训时去掉 `--smoke`。可用 `--stage1-steps`、 `--stage2-steps` 覆盖步数。

## Sharpen fine-tune

独立 sharpen profile 不替换现有 Stage 1/Stage 2 配置。  
它从 Stage 1 state 中保存的 `best_ema` 出发，使用 100% clean bicubic pair，并显式训练：

- `GT - baseline` residual 方向与强度；
- residual correlation；
- Laplacian/high-frequency；
- 合成硬阶跃的 edge slope；
- 过冲与下冲约束。

```powershell
uv run --no-sync python tools/train_from_scratch.py `
  --stage 1 `
  --stage1-config configs/train_sharpen_finetune.toml `
  --initialize-stage1-from outputs/NGU_ce_Sharp_vhigh_x2_from_scratch_stage1.training.pth `
  --stage1-steps 18500 `
  --dataset C:\path\to\ModernAnimation1080_v3\HR_png `
  --validation-hr C:\path\to\ModernAnimation1080_v3\valHR `
  --validation-lr C:\path\to\ModernAnimation1080_v3\valLRbicx2 `
  --output-prefix outputs/NGU_ce_Sharp_vhigh_x2_from_scratch_sharpen `
  --report-dir artifacts/sharpen_finetune
```

步数是训练器的绝对 step；
默认 Stage 1 state 为 10000 step，因此上例新增 8500 step sharpen fine-tune。
选点不只依赖 L1，而使用 `sharpness_score`，同时报告 residual correlation、residual/oracle RMS 比、gradient ratio、Laplacian RMS、edge slope、overshoot 和 undershoot。

## 断点续训

续训同一阶段：

```powershell
uv run --no-sync python tools/train_from_scratch.py `
  --stage 2 `
  --resume-stage2 outputs/NGU_ce_Sharp_vhigh_x2_from_scratch_stage2.training.pth `
  --dataset C:\path\to\Your_Datasets\HR_png `
  --validation-hr C:\path\to\Your_Datasets\valHR `
  --validation-lr C:\path\to\Your_Datasets\valLRbicx2
```

单独启动 Stage 2 时，必须显式传入本次生成的 Stage 1 training state：

```powershell
--stage1-state outputs/NGU_ce_Sharp_vhigh_x2_from_scratch_stage1.training.pth
```

训练状态包含模型、EMA、optimizer、scheduler、D optimizer、RNG、已使用图片索引与 best EMA。

