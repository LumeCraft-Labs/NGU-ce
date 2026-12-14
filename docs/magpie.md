# pth 导出 MagpieFX

`tools/export_pth_to_magpie.py` 将项目 pth 导出为 MagpieFX v4 `.hlsl` effect。

## 导出

```powershell
### powershell 7
uv run python tools/export_pth_to_magpie.py `
  outputs/NGU_ce_Sharp_vhigh_x2.pth `
  --output magpie-effects
```

`--output` 传目录时沿用 PTH 文件名；传 `.hlsl` 路径时使用指定名称。

将生成文件放到 Magpie effect 目录，并与 `StubDefs.hlsli` 保持在同一目录。

## 精度

- 默认 `--precision fp32`：参数以 FP32 字面量嵌入。
- `--precision fp16`：导出前将参数按 nearest-even 转为 FP16。
- `--native-fp16`：网络累计使用 Magpie 的 `MF` 类型；实际是否启用原生 FP16 由 Magpie 配置决定。

效果声明了 `CAPABILITY FP16`，内部特征使用 `R16G16B16A16_FLOAT`。

## 颜色与调度

网络只处理从输入 RGB 提取的 luma。  
只替换 Y，保留线性采样输入图像的 U/V，再合成为 RGB。

