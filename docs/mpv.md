# pth 导出 mpv GLSL

`tools/export_pth_to_mpv.py` 可将项目 pth checkpoint 转换为 mpv `gpu-next` 使用的 `.glsl` 自定义 shader。

## 导出

```powershell
uv run python tools/export_pth_to_mpv.py `
  outputs/NGU_ce_Sharp_vhigh_x2.pth `
  --output mpv-shader
```

## 精度

默认 `--precision fp32` 会嵌入 pth 的 FP32 参数。使用：

```powershell
uv run python tools/export_pth_to_mpv.py `
  outputs/NGU_ce_Sharp_vhigh_x2.pth `
  --precision fp16 `
  --output mpv-shader
```

可将 pth 参数转换为 FP16 nearest-even 后嵌入 GLSL；  
`--native-fp16` 尝试启用原生 FP16 tile 。

## 在 mpv 中使用

https://mpv.io/manual/master/#options-glsl-shader

