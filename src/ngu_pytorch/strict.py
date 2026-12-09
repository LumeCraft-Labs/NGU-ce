"""按源码 CPU 累加顺序执行的慢速 FP32 参考 kernel。"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .ops import (
    BASELINE_A,
    BASELINE_B,
    BASELINE_C,
    BASELINE_D,
    _interleave_x,
    _interleave_y,
)


def strict_correlate(
    source: Tensor,
    weight: Tensor,
    bias: Tensor,
    *,
    activate: bool = True,
) -> Tensor:
    if source.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError("NGU 严格参考路径仅支持 FP32")
    if source.device.type != "cpu":
        raise ValueError("NGU 严格参考路径仅能在 CPU 上运行")
    height, width = source.shape[-2:]
    output_channels = weight.shape[0]
    padded = F.pad(source, (1, 1, 1, 1), mode="replicate")
    result = bias.reshape(1, output_channels, 1, 1).expand(
        source.shape[0], output_channels, height, width
    ).clone()
    for ky in range(3):
        for kx in range(3):
            for input_channel in range(weight.shape[1]):
                sample = padded[
                    :,
                    input_channel,
                    ky : ky + height,
                    kx : kx + width,
                ]
                for output_channel in range(output_channels):
                    product = sample * weight[output_channel, input_channel, ky, kx]
                    result[:, output_channel].add_(product)
    if activate:
        return torch.where(result < 0.0, result * 0.1, result)
    return result


def strict_baseline_pass(source: Tensor, *, horizontal: bool) -> Tensor:
    if horizontal:
        padded = F.pad(source, (2, 2, 0, 0), mode="replicate")
        even_samples = (
            padded[..., :-4],
            padded[..., 1:-3],
            padded[..., 2:-2],
            padded[..., 3:-1],
        )
        odd_samples = (
            padded[..., 1:-3],
            padded[..., 2:-2],
            padded[..., 3:-1],
            padded[..., 4:],
        )
    else:
        padded = F.pad(source, (0, 0, 2, 2), mode="replicate")
        even_samples = (
            padded[..., :-4, :],
            padded[..., 1:-3, :],
            padded[..., 2:-2, :],
            padded[..., 3:-1, :],
        )
        odd_samples = (
            padded[..., 1:-3, :],
            padded[..., 2:-2, :],
            padded[..., 3:-1, :],
            padded[..., 4:, :],
        )
    even_coefficients = (BASELINE_D, BASELINE_B, BASELINE_A, BASELINE_C)
    odd_coefficients = (BASELINE_C, BASELINE_A, BASELINE_B, BASELINE_D)
    even = torch.zeros_like(even_samples[0])
    odd = torch.zeros_like(odd_samples[0])
    for sample, coefficient in zip(even_samples, even_coefficients):
        even.add_(sample * coefficient)
    for sample, coefficient in zip(odd_samples, odd_coefficients):
        odd.add_(sample * coefficient)
    return _interleave_x(even, odd) if horizontal else _interleave_y(even, odd)


def strict_baseline_2x(source: Tensor) -> Tensor:
    return strict_baseline_pass(
        strict_baseline_pass(source, horizontal=True),
        horizontal=False,
    )


def strict_packed_residual(features: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    if features.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError("NGU 严格参考路径仅支持 FP32")
    if features.device.type != "cpu":
        raise ValueError("NGU 严格参考路径仅能在 CPU 上运行")
    padded = F.pad(features, (1, 2, 1, 2), mode="replicate")
    result = bias[0].reshape(1, 1, 1, 1).expand(
        features.shape[0],
        4,
        features.shape[-2] + 2,
        features.shape[-1] + 2,
    ).clone()
    for input_channel in range(weight.shape[1]):
        for dy in (0, 1):
            sample_y = (
                padded[:, input_channel, 1:, :]
                if dy == 0
                else padded[:, input_channel, :-1, :]
            )
            for dx in (0, 1):
                sample = sample_y[:, :, 1:] if dx == 0 else sample_y[:, :, :-1]
                for lane in range(4):
                    kernel_y = lane // 2 + dy * 2
                    kernel_x = lane % 2 + dx * 2
                    product = sample * weight[0, input_channel, kernel_y, kernel_x]
                    result[:, lane].add_(product)
    return result

