"""将推理模型复制为可训练的蒸馏学生模型。"""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .catalog import select_model
from .model import NGU2x
from .weights import LayerParameters, LoadedModel


def as_trainable(model: NGU2x, *, copy_model: bool = True) -> NGU2x:
    """将可持久化权重 buffer 转为可训练参数，保留非持久 baseline。"""
    trainable = deepcopy(model) if copy_model else model
    for module in trainable.modules():
        for name, value in tuple(module._buffers.items()):
            if name in module._non_persistent_buffers_set:
                continue
            delattr(module, name)
            module.register_parameter(
                name,
                nn.Parameter(value.detach().clone()),
            )
    return trainable.train()


def initialize_trainable_parameters(
    model: NGU2x,
    *,
    seed: int,
    init_gain: float,
) -> NGU2x:
    if init_gain <= 0:
        raise ValueError("init_gain 必须为正数")
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                nn.init.xavier_uniform_(
                    parameter,
                    gain=init_gain,
                    generator=generator,
                )
            else:
                parameter.zero_()
    return model


def create_trainable_model(
    *,
    mode: str = "sharp",
    quality: str = "very_high",
    option: int = 0,
    seed: int = 2026,
    init_gain: float = 1.0,
) -> NGU2x:
    """仅由目录形状创建随机初始化模型，不读取任何权重档或 checkpoint。"""
    spec = select_model(mode, quality, option)
    layers: list[LayerParameters] = []
    for stage in spec.stages:
        layers.append(
            LayerParameters(
                index=stage.index,
                in_channels=stage.in_channels,
                out_channels=stage.out_channels,
                kernel_size=stage.kernel_size,
                weight=torch.empty(
                    (
                        stage.out_channels,
                        stage.in_channels,
                        stage.kernel_size,
                        stage.kernel_size,
                    ),
                    dtype=torch.float32,
                ),
                bias=torch.zeros(stage.out_channels, dtype=torch.float32),
            )
        )
    head_count = 3 if spec.is_aa else 1
    model = NGU2x(
        LoadedModel(
            spec=spec,
            body=tuple(layers[:-head_count]),
            heads=tuple(layers[-head_count:]),
        )
    )
    return initialize_trainable_parameters(
        as_trainable(model, copy_model=False),
        seed=seed,
        init_gain=init_gain,
    )


def clone_trainable_student(
    teacher: NGU2x,
    *,
    seed: int = 0,
    init_gain: float = 1.0,
) -> NGU2x:
    """随机初始化与教师结构相同、仅保留基线为 buffer 的学生模型。"""
    return initialize_trainable_parameters(
        as_trainable(teacher),
        seed=seed,
        init_gain=init_gain,
    )
