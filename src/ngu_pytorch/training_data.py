"""从零训练使用的 luma 图像读取、采样与验证配对。"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset


BT709_LUMA = (0.2126, 0.7152, 0.0722)


def png_paths(root: str | Path) -> list[Path]:
    directory = Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"PNG 目录不存在：{directory}")
    paths = sorted(directory.rglob("*.png"))
    if not paths:
        raise ValueError(f"目录中没有 PNG 图像：{directory}")
    return paths


def paired_png_paths(
    gt_root: str | Path,
    lq_root: str | Path,
) -> list[tuple[Path, Path]]:
    gt = {path.name: path for path in png_paths(gt_root)}
    lq = {path.name: path for path in png_paths(lq_root)}
    if not gt or not lq:
        raise ValueError("验证目录不能为空")
    gt_only = sorted(gt.keys() - lq.keys())
    lq_only = sorted(lq.keys() - gt.keys())
    if gt_only or lq_only:
        raise ValueError(
            "验证 GT/LQ 文件名不匹配："
            f"GT-only={gt_only[:3]}，LQ-only={lq_only[:3]}"
        )
    return [(gt[name], lq[name]) for name in sorted(gt)]


def rgb_to_luma(rgb: Tensor) -> Tensor:
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError("RGB 输入必须为 (3, H, W)")
    return (
        rgb[0] * BT709_LUMA[0]
        + rgb[1] * BT709_LUMA[1]
        + rgb[2] * BT709_LUMA[2]
    ).unsqueeze(0)


def load_luma(path: Path) -> Tensor:
    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    except OSError as exc:
        raise ValueError(f"无法读取 PNG 图像：{path}") from exc
    return rgb_to_luma(torch.from_numpy(rgb).permute(2, 0, 1) / 255.0)


class LumaTrainingDataset(Dataset[tuple[Tensor, int]]):
    def __init__(
        self,
        paths: Sequence[Path],
        *,
        source_crop_size: int,
        hflip: bool = True,
    ) -> None:
        if not paths:
            raise ValueError("训练图像列表不能为空")
        if source_crop_size <= 0:
            raise ValueError("source_crop_size 必须为正数")
        self.paths = tuple(paths)
        self.source_crop_size = source_crop_size
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                width, height = image.size
                if (
                    width < self.source_crop_size
                    or height < self.source_crop_size
                ):
                    raise ValueError(
                        f"训练图像小于 source crop：{path} "
                        f"({width}×{height})"
                    )
                left = random.randrange(width - self.source_crop_size + 1)
                top = random.randrange(height - self.source_crop_size + 1)
                crop = image.crop(
                    (
                        left,
                        top,
                        left + self.source_crop_size,
                        top + self.source_crop_size,
                    )
                )
                rgb = np.asarray(crop.convert("RGB"), dtype=np.float32).copy()
        except OSError as exc:
            raise ValueError(f"无法读取训练图像：{path}") from exc
        source = rgb_to_luma(
            torch.from_numpy(rgb).permute(2, 0, 1) / 255.0
        )
        if self.hflip and random.random() < 0.5:
            source = source.flip(-1)
        return source.contiguous(), index


class LumaValidationDataset(Dataset[tuple[Tensor, Tensor, str]]):
    def __init__(self, pairs: Sequence[tuple[Path, Path]]) -> None:
        if not pairs:
            raise ValueError("验证图像列表不能为空")
        self.pairs = tuple(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str]:
        gt_path, lq_path = self.pairs[index]
        return load_luma(gt_path), load_luma(lq_path), gt_path.name


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (1 << 32)
    random.seed(seed)
    np.random.seed(seed)
