"""匹配已审计 NGU 2× CPU 计算图的 PyTorch 运算。"""
from __future__ import annotations

import struct

import torch
import torch.nn.functional as F
from torch import Tensor


def _float_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


BASELINE_A = _float_from_bits(0x3F5F3333)
BASELINE_B = _float_from_bits(0x3E766666)
BASELINE_C = _float_from_bits(0xBDACCCCD)
BASELINE_D = _float_from_bits(0xBCE66666)


def _validating_eagerly() -> bool:
    return not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing()


def validate_source(source: Tensor, expected_dtype: torch.dtype | None = None) -> None:
    eager = _validating_eagerly()
    if not source.is_floating_point():
        raise TypeError("NGU 输入必须是浮点张量")
    if expected_dtype is not None and source.dtype != expected_dtype:
        raise TypeError(
            f"NGU 输入 dtype {source.dtype} 与模型 dtype {expected_dtype} 不匹配"
        )
    if eager:
        if source.ndim != 4 or source.shape[1] != 1:
            raise ValueError("NGU 输入形状必须为 (batch, 1, height, width)")
        if source.shape[-2] <= 0 or source.shape[-1] <= 0:
            raise ValueError("NGU 输入空间维度必须为正数")
        if not bool(torch.isfinite(source).all().item()):
            raise ValueError("NGU 输入包含 NaN 或 Inf")


def correlate(
    source: Tensor,
    weight: Tensor,
    bias: Tensor,
    *,
    activate: bool = True,
) -> Tensor:
    if _validating_eagerly():
        if weight.ndim != 4 or weight.shape[2:] != (3, 3):
            raise ValueError("NGU body/head correlation 必须使用 3×3 kernel")
        if weight.shape[1] != source.shape[1]:
            raise ValueError("NGU correlation 输入通道不匹配")
    padded = F.pad(source, (1, 1, 1, 1), mode="replicate")
    result = F.conv2d(padded, weight, bias)
    if activate:
        result = F.leaky_relu(result, negative_slope=0.1)
    return result


def _interleave_x(even: Tensor, odd: Tensor) -> Tensor:
    return torch.stack((even, odd), dim=-1).flatten(start_dim=-2)


def _interleave_y(even: Tensor, odd: Tensor) -> Tensor:
    return torch.stack((even, odd), dim=3).flatten(start_dim=2, end_dim=3)


def baseline_pass(source: Tensor, *, horizontal: bool) -> Tensor:
    if _validating_eagerly() and source.shape[1] != 1:
        raise ValueError("NGU baseline 只接受单通道输入")
    if horizontal:
        padded = F.pad(source, (2, 2, 0, 0), mode="replicate")
        samples = (
            padded[..., :-4],
            padded[..., 1:-3],
            padded[..., 2:-2],
            padded[..., 3:-1],
            padded[..., 4:],
        )
    else:
        padded = F.pad(source, (0, 0, 2, 2), mode="replicate")
        samples = (
            padded[..., :-4, :],
            padded[..., 1:-3, :],
            padded[..., 2:-2, :],
            padded[..., 3:-1, :],
            padded[..., 4:, :],
        )
    even = samples[0] * BASELINE_D
    even = even + samples[1] * BASELINE_B
    even = even + samples[2] * BASELINE_A
    even = even + samples[3] * BASELINE_C
    odd = samples[1] * BASELINE_C
    odd = odd + samples[2] * BASELINE_A
    odd = odd + samples[3] * BASELINE_B
    odd = odd + samples[4] * BASELINE_D
    return _interleave_x(even, odd) if horizontal else _interleave_y(even, odd)


def baseline_2x(source: Tensor) -> Tensor:
    return baseline_pass(baseline_pass(source, horizontal=True), horizontal=False)


def transposed_baseline_2x(
    source: Tensor,
    horizontal_weight: Tensor,
    vertical_weight: Tensor,
) -> Tensor:
    """用两个 1×8/8×1 ConvTranspose 实现 NGU 两相四抽头 baseline。"""
    if _validating_eagerly() and (
        horizontal_weight.shape != (1, 1, 1, 8)
        or vertical_weight.shape != (1, 1, 8, 1)
    ):
        raise ValueError("NGU transposed baseline kernel 形状无效")
    padded_x = F.pad(source, (2, 2, 0, 0), mode="replicate")
    baseline_x = F.conv_transpose2d(
        padded_x,
        horizontal_weight,
        stride=(1, 2),
        padding=(0, 3),
    )[..., 4:-4]
    padded_y = F.pad(baseline_x, (0, 0, 2, 2), mode="replicate")
    return F.conv_transpose2d(
        padded_y,
        vertical_weight,
        stride=(2, 1),
        padding=(3, 0),
    )[..., 4:-4, :]


def packed_residual(features: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    if _validating_eagerly():
        if weight.ndim != 4 or weight.shape[0] != 1 or weight.shape[2:] != (4, 4):
            raise ValueError("NGU 残差 head 必须使用 1×Ci 的 4×4 kernel")
        if weight.shape[1] != features.shape[1] or bias.numel() != 1:
            raise ValueError("NGU 残差 head 形状不匹配")

    padded = F.pad(features, (1, 2, 1, 2), mode="replicate")
    total = padded[:, :1, 1:, 1:] * 0.0
    total = (total + bias.reshape(1, 1, 1, 1)).expand(-1, 4, -1, -1).clone()
    for dy in (0, 1):
        sample_y = padded[:, :, 1:, :] if dy == 0 else padded[:, :, :-1, :]
        for dx in (0, 1):
            sample = sample_y[:, :, :, 1:] if dx == 0 else sample_y[:, :, :, :-1]
            lane_weights = torch.stack(
                (
                    weight[0, :, dy * 2, dx * 2],
                    weight[0, :, dy * 2, dx * 2 + 1],
                    weight[0, :, dy * 2 + 1, dx * 2],
                    weight[0, :, dy * 2 + 1, dx * 2 + 1],
                ),
                dim=0,
            )
            total = total + torch.einsum("bchw,lc->blhw", sample, lane_weights)
    return total


def transposed_residual(
    features: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> Tensor:
    """直接执行等价的 stride-2 ConvTranspose2d residual 图。"""
    if _validating_eagerly() and (
        weight.ndim != 4
        or weight.shape[0] != 1
        or weight.shape[2:] != (4, 4)
        or weight.shape[1] != features.shape[1]
        or bias.numel() != 1
    ):
        raise ValueError("NGU transposed residual head 形状无效")
    padded = F.pad(features, (1, 1, 1, 1), mode="replicate")
    result = F.conv_transpose2d(
        padded,
        weight.transpose(0, 1),
        bias,
        stride=2,
        padding=1,
    )
    return result[..., 2:-2, 2:-2]


def residual_combine(packed: Tensor, baseline: Tensor) -> Tensor:
    if _validating_eagerly():
        if packed.shape[1] != 4 or baseline.shape[1] != 1:
            raise ValueError("NGU residual combine 需要 4 通道 packed 输出")
        if packed.shape[-1] < 3 or packed.shape[-2] < 3:
            raise ValueError("NGU packed residual 尺寸过小")
    phase_00 = packed[:, 3:4, :-2, :-2]
    phase_01 = packed[:, 2:3, :-2, 1:-1]
    phase_10 = packed[:, 1:2, 1:-1, :-2]
    phase_11 = packed[:, 0:1, 1:-1, 1:-1]
    upper = _interleave_x(phase_00, phase_01)
    lower = _interleave_x(phase_10, phase_11)
    residual = _interleave_y(upper, lower)
    return baseline + residual


def aa_combine(source: Tensor, packed_heads: Tensor) -> Tensor:
    if _validating_eagerly() and (
        source.shape[1] != 1 or packed_heads.shape[1] not in (3, 4)
    ):
        raise ValueError("NGU AA combine 需要单通道源图和 3/4 通道 packed head")
    padded = F.pad(source, (0, 1, 0, 1), mode="replicate")
    origin = padded[..., :-1, :-1]
    east = padded[..., :-1, 1:]
    south = padded[..., 1:, :-1]
    southeast = padded[..., 1:, 1:]
    horizontal_sum = origin + east
    vertical_sum = origin + south
    diagonal_sum = horizontal_sum + south
    even_even = origin
    odd_even = horizontal_sum * 0.5 + packed_heads[:, 1:2]
    even_odd = vertical_sum * 0.5 + packed_heads[:, 0:1]
    odd_odd = (
        (diagonal_sum + southeast) * 0.25
        + packed_heads[:, 2:3]
    )
    packed_phases = torch.cat(
        (even_even, odd_even, even_odd, odd_odd),
        dim=1,
    )
    return F.pixel_shuffle(packed_phases, 2)

