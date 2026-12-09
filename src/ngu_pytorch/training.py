"""将推理模型复制为可训练的蒸馏学生模型。"""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .model import NGU2x


def clone_trainable_student(
    teacher: NGU2x,
    *,
    seed: int = 0,
    init_gain: float = 1.0,
) -> NGU2x:
    """随机初始化与教师结构相同、仅保留基线为 buffer 的学生模型。"""
    if init_gain <= 0:
        raise ValueError("init_gain 必须为正数")
    student = deepcopy(teacher)
    for module in student.modules():
        persistent_names = set(module.state_dict())
        for name in tuple(module._buffers):
            if name not in persistent_names:
                continue
            value = module._buffers.pop(name)
            module.register_parameter(
                name,
                nn.Parameter(value.detach().clone()),
            )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in student.parameters():
            if parameter.ndim >= 2:
                nn.init.xavier_uniform_(
                    parameter,
                    gain=init_gain,
                    generator=generator,
                )
            else:
                parameter.zero_()
    return student.train()
