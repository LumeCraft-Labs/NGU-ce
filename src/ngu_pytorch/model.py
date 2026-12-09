"""PyTorch NGU 2× 模型。"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .catalog import ModelSpec, select_model
from .ops import (
    BASELINE_A,
    BASELINE_B,
    BASELINE_C,
    BASELINE_D,
    aa_combine,
    correlate,
    residual_combine,
    transposed_baseline_2x,
    transposed_residual,
    validate_source,
)
from .strict import strict_baseline_2x, strict_correlate, strict_packed_residual
from .weights import LayerParameters, LoadedModel, load_model_parameters


class NGULayer(nn.Module):
    def __init__(self, layer: LayerParameters) -> None:
        super().__init__()
        self.in_channels = layer.in_channels
        self.out_channels = layer.out_channels
        self.kernel_size = layer.kernel_size
        self.stage_index = layer.index
        self.register_buffer("weight", layer.weight.detach().clone().contiguous())
        self.register_buffer("bias", layer.bias.detach().clone().contiguous())

    def forward(self, source: Tensor, *, activate: bool = True) -> Tensor:
        if self.kernel_size != 3:
            raise RuntimeError("NGULayer 只支持 3×3 correlation")
        return correlate(source, self.weight, self.bias, activate=activate)


def _aa_head(heads: tuple[LayerParameters, ...]) -> LayerParameters:
    if len(heads) != 3:
        raise ValueError("AA 模型必须恰好包含三个输出 head")
    first = heads[0]
    if any(
        head.in_channels != first.in_channels
        or head.out_channels != 1
        or head.kernel_size != 3
        for head in heads
    ):
        raise ValueError("AA 输出 head 无效")
    weight = torch.zeros(
        (4, first.in_channels, 3, 3),
        dtype=first.weight.dtype,
        device=first.weight.device,
    )
    for lane, source_head in enumerate((heads[1], heads[0], heads[2])):
        weight[lane] = source_head.weight[0]
    bias = torch.zeros((4,), dtype=first.bias.dtype, device=first.bias.device)
    for lane, head in enumerate(heads):
        bias[lane] = head.bias[0]
    return LayerParameters(
        index=-1,
        in_channels=first.in_channels,
        out_channels=4,
        kernel_size=3,
        weight=weight,
        bias=bias,
    )


class NGU2x(nn.Module):
    """使用 FP32 参考 buffer 的 NGU 原生 2× luma 模型。"""

    def __init__(self, loaded: LoadedModel) -> None:
        super().__init__()
        self.model_id = loaded.spec.id
        self.mode = loaded.spec.mode
        self.quality = loaded.spec.quality
        self.option = loaded.spec.option
        self.scale = loaded.spec.scale
        self.is_aa = loaded.is_aa
        baseline_kernel = torch.tensor(
            [
                BASELINE_D,
                BASELINE_C,
                BASELINE_B,
                BASELINE_A,
                BASELINE_A,
                BASELINE_B,
                BASELINE_C,
                BASELINE_D,
            ],
            dtype=torch.float32,
        )
        self.register_buffer(
            "baseline_kernel_horizontal",
            baseline_kernel.reshape(1, 1, 1, 8),
            persistent=False,
        )
        self.register_buffer(
            "baseline_kernel_vertical",
            baseline_kernel.reshape(1, 1, 8, 1),
            persistent=False,
        )
        self.body = nn.ModuleList(NGULayer(layer) for layer in loaded.body)
        if loaded.is_aa:
            self.head = NGULayer(_aa_head(loaded.heads))
        else:
            head = loaded.heads[0]
            self.head_in_channels = head.in_channels
            self.register_buffer("head_weight", head.weight.detach().clone().contiguous())
            self.register_buffer("head_bias", head.bias.detach().clone().contiguous())

    @classmethod
    def from_weights(
        cls,
        weights_root: str | Path,
        *,
        mode: str,
        quality: str,
        option: int = 0,
    ) -> "NGU2x":
        spec = select_model(mode, quality, option)
        return cls(load_model_parameters(weights_root, spec))

    @classmethod
    def from_model(
        cls,
        weights_root: str | Path,
        spec: ModelSpec,
    ) -> "NGU2x":
        return cls(load_model_parameters(weights_root, spec))

    @property
    def dtype(self) -> torch.dtype:
        return self.head.weight.dtype if self.is_aa else self.head_weight.dtype

    def forward(self, source: Tensor) -> Tensor:
        validate_source(source, self.dtype)
        features = source
        for layer in self.body:
            features = layer(features)
        if self.is_aa:
            packed_heads = correlate(
                features,
                self.head.weight[:3],
                self.head.bias[:3],
                activate=False,
            )
            return aa_combine(source, packed_heads)
        baseline = transposed_baseline_2x(
            source,
            self.baseline_kernel_horizontal,
            self.baseline_kernel_vertical,
        )
        residual = transposed_residual(
            features,
            self.head_weight,
            self.head_bias,
        )
        return baseline + residual

    def strict_forward(self, source: Tensor) -> Tensor:
        """以兼容源码的累加顺序执行慢速 FP32 CPU 路径。"""
        validate_source(source, self.dtype)
        if source.dtype != torch.float32 or source.device.type != "cpu":
            raise TypeError("strict_forward 只接受 CPU float32 张量")
        features = source
        for layer in self.body:
            features = strict_correlate(
                features,
                layer.weight,
                layer.bias,
                activate=True,
            )
        if self.is_aa:
            packed_heads = strict_correlate(
                features,
                self.head.weight[:3],
                self.head.bias[:3],
                activate=False,
            )
            return aa_combine(source, packed_heads)
        baseline = strict_baseline_2x(source)
        packed = strict_packed_residual(
            features,
            self.head_weight,
            self.head_bias,
        )
        return residual_combine(packed, baseline)

