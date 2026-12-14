"""NGU pth shader 导出的公共参数读取工具。"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import Tensor

from .checkpoint import load_checkpoint
from .model import NGU2x


QUALITIES = ("low", "medium", "high", "very_high")
MODE_STEMS = {"aa": "AA", "soft": "Soft", "standard": "Std", "sharp": "Sharp"}
QUALITY_STEMS = {"low": "low", "medium": "medium", "high": "high", "very_high": "vhigh"}

ShaderLayer = tuple[int, int, tuple[float, ...], tuple[float, ...]]


def shader_stem_from_id(model_id: str) -> str:
    for family in ("aa", "soft", "standard", "sharp"):
        prefix = family + "_2x_"
        if not model_id.startswith(prefix):
            continue
        suffix = model_id[len(prefix):]
        for quality in QUALITIES:
            if suffix == quality:
                option = 0
                break
            marker = quality + "_option"
            if suffix.startswith(marker):
                option = int(suffix[len(marker):])
                break
        else:
            raise ValueError(f"unknown model quality: {model_id}")
        stem = f"NGU_ce_{MODE_STEMS[family]}_{QUALITY_STEMS[quality]}"
        if family == "sharp" and option:
            stem += f"_opt{option}"
        return stem + "_x2"
    raise ValueError(f"unknown model family: {model_id}")


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def tensor_values(tensor: Tensor, precision: str, name: str) -> tuple[float, ...]:
    source = tensor.detach().to(device="cpu")
    if not torch.isfinite(source).all():
        raise ValueError(f"PTH 参数包含非有限值：{name}")
    if precision == "fp16":
        source = source.to(dtype=torch.float16).to(dtype=torch.float32)
    elif precision != "fp32":
        raise ValueError(f"不支持的权重精度：{precision}")
    if not torch.isfinite(source).all():
        raise ValueError(f"PTH 参数无法安全转换到 FP16：{name}")
    return tuple(float(value) for value in source.contiguous().reshape(-1).tolist())


def layer_values(
    in_channels: int,
    out_channels: int,
    weight: Tensor,
    bias: Tensor,
    precision: str,
    name: str,
) -> ShaderLayer:
    expected_weight = (out_channels, in_channels, *weight.shape[-2:])
    if tuple(weight.shape) != expected_weight or bias.numel() != out_channels:
        raise ValueError(f"PTH 参数形状无效：{name}")
    return (
        in_channels,
        out_channels,
        tensor_values(weight, precision, f"{name}.weight"),
        tensor_values(bias, precision, f"{name}.bias"),
    )


def load_pth_layers(
    checkpoint: Path,
    precision: str,
) -> tuple[NGU2x, list[ShaderLayer]]:
    model = load_checkpoint(checkpoint).cpu().eval()
    if model.scale != 2:
        raise ValueError(f"shader 导出器只支持 2× 模型：{model.model_id}")
    layers = [
        layer_values(
            module.in_channels,
            module.out_channels,
            module.weight,
            module.bias,
            precision,
            f"body.{index}",
        )
        for index, module in enumerate(model.body)
    ]
    if model.is_aa:
        ci = model.head.in_channels
        for index, (weight_lane, bias_lane) in enumerate(
            ((1, 0), (0, 1), (2, 2)),
        ):
            layers.append(
                layer_values(
                    ci,
                    1,
                    model.head.weight[weight_lane : weight_lane + 1],
                    model.head.bias[bias_lane : bias_lane + 1],
                    precision,
                    f"head.{index}",
                )
            )
    else:
        layers.append(
            layer_values(
                model.head_in_channels,
                1,
                model.head_weight,
                model.head_bias,
                precision,
                "head",
            )
        )
    body_count = len(layers) - (3 if model.is_aa else 1)
    if body_count not in (3, 5, 6, 8):
        raise ValueError(f"不支持的 NGU body stage 数量：{body_count}")
    return model, layers

