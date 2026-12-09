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

