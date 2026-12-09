# pth 蒸馏学生模型

学生模型保留与教师模型相同网络结构，所有可学习权重从随机值初始化。

## 准备

蒸馏训练需要 Pillow：

```powershell
uv sync --extra train
```

## 运行示例

以 `NGU_ce_Sharp_vhigh_x2.pth` 为教师，使用 HR 目录在线生成 2× LR tile：

```powershell
uv run --no-sync python tools/distill_pth.py `
  outputs/NGU_ce_Sharp_vhigh_x2.pth `
  --dataset C:\path\to\Your_Datasets\HR_png `
  --validation-lr C:\path\to\Your_Datasets\valLRbicx2 `
  --output outputs/NGU_ce_Sharp_vhigh_x2_distilled_test.pth `
  --batch-size 16 `
  --steps 300
```

默认学生 checkpoint 写入 `outputs/NGU_ce_distilled_test.pth`，JSON 报告写入 `artifacts/distill-report.json`。

## 数据覆盖与报告

- 默认 `--max-images 0`，使用数据目录中的全部图片。
- 每个 shuffle epoch 内不会重复选择图片；如果请求步数不足，训练器会自动延长。
- `available_png_count` 表示目录中可用的图片总数。
- `selected_png_count` 表示本次选入训练池的图片总数。
- `used_png_count` 表示实际参与训练的唯一图片数。
- `training_sample_count` 表示训练样本总次数。
- `completed_shuffle_epochs` 表示完整遍历的 shuffle 轮数。

