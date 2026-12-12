"""NGU luma 训练使用的可配置温和二阶退化。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class DegradationConfig:
    scale: int = 2
    source_crop_size: int = 400
    gt_size: int = 128
    clean_prob: float = 0.0
    preserve_dc: bool = False
    resize_prob: tuple[float, float, float] = (0.2, 0.7, 0.1)
    resize_range: tuple[float, float] = (0.7, 1.3)
    gaussian_noise_prob: float = 0.3
    noise_range: tuple[float, float] = (1.0, 5.0)
    poisson_scale_range: tuple[float, float] = (0.05, 0.3)
    jpeg_range: tuple[float, float] = (80.0, 95.0)
    blur_kernel_size: int = 13
    blur_sigma: tuple[float, float] = (0.2, 1.5)
    sinc_prob: float = 0.05
    second_blur_prob: float = 0.15
    resize_prob2: tuple[float, float, float] = (0.3, 0.4, 0.3)
    resize_range2: tuple[float, float] = (0.75, 1.2)
    gaussian_noise_prob2: float = 0.2
    noise_range2: tuple[float, float] = (1.0, 4.0)
    poisson_scale_range2: tuple[float, float] = (0.05, 0.2)
    jpeg_range2: tuple[float, float] = (85.0, 95.0)
    blur_kernel_size2: int = 9
    blur_sigma2: tuple[float, float] = (0.2, 0.8)
    sinc_prob2: float = 0.05
    final_sinc_prob: float = 0.1

    def report(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.scale != 2:
            raise ValueError("NGU 训练目前只支持 2× scale")
        if self.gt_size <= 0 or self.gt_size > self.source_crop_size:
            raise ValueError("gt_size 必须为不超过 source_crop_size 的正数")
        if self.gt_size % self.scale:
            raise ValueError("gt_size 必须能被 scale 整除")
        if self.source_crop_size % self.scale:
            raise ValueError("source_crop_size 必须能被 scale 整除")
        for name in ("blur_kernel_size", "blur_kernel_size2"):
            size = getattr(self, name)
            if size <= 0 or size % 2 == 0:
                raise ValueError(f"{name} 必须为正奇数")
        for name in ("resize_prob", "resize_prob2"):
            probabilities = getattr(self, name)
            if (
                len(probabilities) != 3
                or any(value < 0 for value in probabilities)
                or sum(probabilities) <= 0
            ):
                raise ValueError(f"{name} 必须为三个非负数且和为正")
        for name in (
            "resize_range",
            "resize_range2",
            "noise_range",
            "noise_range2",
            "poisson_scale_range",
            "poisson_scale_range2",
            "jpeg_range",
            "jpeg_range2",
            "blur_sigma",
            "blur_sigma2",
        ):
            values = tuple(getattr(self, name))
            if len(values) != 2:
                raise ValueError(f"{name} 必须包含两个边界值")
            low, high = values
            if low > high:
                raise ValueError(f"{name} 的下界不能大于上界")
            if name in ("resize_range", "resize_range2") and low <= 0:
                raise ValueError(f"{name} 必须为正数范围")
            if name.startswith("poisson_scale") and low <= 0:
                raise ValueError(f"{name} 必须为正数范围")
        for name in (
            "gaussian_noise_prob",
            "sinc_prob",
            "second_blur_prob",
            "gaussian_noise_prob2",
            "sinc_prob2",
            "final_sinc_prob",
            "clean_prob",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} 必须位于 [0, 1]")


_JPEG_LUMA_QUANT = torch.tensor(
    [
        16,
        11,
        10,
        16,
        24,
        40,
        51,
        61,
        12,
        12,
        14,
        19,
        26,
        58,
        60,
        55,
        14,
        13,
        16,
        24,
        40,
        57,
        69,
        56,
        14,
        17,
        22,
        29,
        51,
        87,
        80,
        62,
        18,
        22,
        37,
        56,
        68,
        109,
        103,
        77,
        24,
        35,
        55,
        64,
        81,
        104,
        113,
        92,
        49,
        64,
        78,
        87,
        103,
        121,
        120,
        101,
        72,
        92,
        95,
        98,
        112,
        100,
        103,
        99,
    ],
    dtype=torch.float32,
).reshape(8, 8)


def _uniform(
    batch: int,
    low: float,
    high: float,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    value = torch.rand(
        batch,
        device=device,
        generator=generator,
    )
    return value * (high - low) + low


def _random_gaussian_kernel(
    batch: int,
    kernel_size: int,
    sigma_range: tuple[float, float],
    sinc_prob: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    center = (kernel_size - 1) / 2
    coordinate = torch.arange(kernel_size, device=device, dtype=dtype) - center
    y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
    sigma = _uniform(
        batch,
        sigma_range[0],
        sigma_range[1],
        device=device,
        generator=generator,
    ).reshape(batch, 1, 1)
    isotropic = torch.rand(
        batch,
        1,
        1,
        device=device,
        generator=generator,
    ) < 0.55
    ratio = torch.where(
        isotropic,
        torch.ones_like(sigma),
        _uniform(
            batch,
            0.55,
            0.95,
            device=device,
            generator=generator,
        ).reshape(batch, 1, 1),
    )
    angle = _uniform(
        batch,
        -math.pi,
        math.pi,
        device=device,
        generator=generator,
    ).reshape(batch, 1, 1)
    cos_angle = angle.cos()
    sin_angle = angle.sin()
    rotated_x = cos_angle * x.unsqueeze(0) + sin_angle * y.unsqueeze(0)
    rotated_y = -sin_angle * x.unsqueeze(0) + cos_angle * y.unsqueeze(0)
    kernel = torch.exp(
        -0.5
        * (
            (rotated_x / sigma).square()
            + (rotated_y / (sigma * ratio)).square()
        )
    )
    kernel = kernel / kernel.sum(dim=(-2, -1), keepdim=True)

    cutoff = _uniform(
        batch,
        math.pi / 5,
        math.pi,
        device=device,
        generator=generator,
    ).reshape(batch, 1, 1)
    sinc_x = cutoff / math.pi * torch.sinc(cutoff / math.pi * x.unsqueeze(0))
    sinc_y = cutoff / math.pi * torch.sinc(cutoff / math.pi * y.unsqueeze(0))
    sinc_kernel = sinc_x * sinc_y
    sinc_kernel = sinc_kernel / sinc_kernel.sum(dim=(-2, -1), keepdim=True)
    use_sinc = (
        torch.rand(
            batch,
            device=device,
            generator=generator,
        )
        < sinc_prob
    ).reshape(batch, 1, 1)
    return torch.where(use_sinc, sinc_kernel, kernel).unsqueeze(1)


def apply_batch_kernel(
    image: Tensor,
    kernel: Tensor,
) -> Tensor:
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("luma 退化输入必须为 (B, 1, H, W)")
    if kernel.ndim != 4 or kernel.shape[0] != image.shape[0] or kernel.shape[1] != 1:
        raise ValueError("blur kernel 必须为 (B, 1, K, K)")
    kernel_size = kernel.shape[-1]
    if kernel_size % 2 == 0:
        raise ValueError("blur kernel 必须为奇数尺寸")
    padding = kernel_size // 2
    padded = F.pad(image, (padding, padding, padding, padding), mode="replicate")
    grouped = padded.transpose(0, 1).contiguous()
    output = F.conv2d(grouped, kernel, groups=image.shape[0])
    output = output.transpose(0, 1).contiguous()
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("blur 卷积产生非有限值")
    return output


def random_blur(
    image: Tensor,
    *,
    kernel_size: int,
    sigma_range: tuple[float, float],
    sinc_prob: float,
    generator: torch.Generator | None,
) -> Tensor:
    kernel = _random_gaussian_kernel(
        image.shape[0],
        kernel_size,
        sigma_range,
        sinc_prob,
        device=image.device,
        dtype=image.dtype,
        generator=generator,
    )
    return apply_batch_kernel(image, kernel)


def random_resize(
    image: Tensor,
    probabilities: tuple[float, float, float],
    scale_range: tuple[float, float],
    *,
    target_size: tuple[int, int] | None = None,
) -> Tensor:
    choice = random.choices(("up", "down", "keep"), weights=probabilities, k=1)[0]
    reference_size = (
        target_size
        if target_size is not None
        else (image.shape[-2], image.shape[-1])
    )
    if choice == "up":
        scale = random.uniform(1.0, scale_range[1])
    elif choice == "down":
        scale = random.uniform(scale_range[0], 1.0)
    else:
        scale = 1.0
    output_size = (
        max(1, round(reference_size[0] * scale)),
        max(1, round(reference_size[1] * scale)),
    )
    if output_size == (image.shape[-2], image.shape[-1]):
        return image.contiguous()
    modes = (
        ("bilinear", "bicubic")
        if image.device.type == "cuda"
        else ("area", "bilinear", "bicubic")
    )
    mode = random.choice(modes)
    integer_area_downsample = (
        output_size[0] < image.shape[-2]
        and output_size[1] < image.shape[-1]
        and image.shape[-2] % output_size[0] == 0
        and image.shape[-1] % output_size[1] == 0
    )
    if mode == "area" and not integer_area_downsample:
        mode = random.choice(("bilinear", "bicubic"))
    kwargs: dict[str, Any] = {}
    if mode != "area":
        kwargs["align_corners"] = False
    output = F.interpolate(image, size=output_size, mode=mode, **kwargs)
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError(
            f"resize 产生非有限值：mode={mode}, input={tuple(image.shape)}, "
            f"output={output_size}"
        )
    return output


def add_random_noise(
    image: Tensor,
    *,
    gaussian_prob: float,
    gaussian_range: tuple[float, float],
    poisson_range: tuple[float, float],
    generator: torch.Generator | None,
) -> Tensor:
    batch, _, _, _ = image.shape
    if random.random() < gaussian_prob:
        sigma = _uniform(
            batch,
            gaussian_range[0],
            gaussian_range[1],
            device=image.device,
            generator=generator,
        ).reshape(batch, 1, 1, 1) / 255.0
        noise = torch.randn(
            image.shape,
            device=image.device,
            dtype=image.dtype,
            generator=generator,
        )
        output = image + noise * sigma
    else:
        scale = _uniform(
            batch,
            poisson_range[0],
            poisson_range[1],
            device=image.device,
            generator=generator,
        ).reshape(batch, 1, 1, 1)
        positive = image.clamp_min(0.0)
        rate = positive / scale
        if not bool(torch.isfinite(rate).all()):
            raise RuntimeError("Poisson rate 包含非有限值")
        if float(rate.min()) < 0:
            raise RuntimeError("Poisson rate 包含负值")
        output = torch.poisson(rate, generator=generator) * scale
    return output.clamp(0.0, 1.0)


def _dct_matrix(device: torch.device, dtype: torch.dtype) -> Tensor:
    coordinate = torch.arange(8, device=device, dtype=dtype)
    frequency = torch.arange(8, device=device, dtype=dtype)
    matrix = torch.cos(
        (2 * coordinate.unsqueeze(0) + 1)
        * frequency.unsqueeze(1)
        * math.pi
        / 16
    )
    matrix[0] *= 1 / math.sqrt(2)
    return matrix / 2


def jpeg_luma(
    image: Tensor,
    quality_range: tuple[float, float],
    *,
    generator: torch.Generator | None,
) -> Tensor:
    batch, _, height, width = image.shape
    pad_h = (-height) % 8
    pad_w = (-width) % 8
    if pad_h or pad_w:
        image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
    padded_h, padded_w = image.shape[-2:]
    blocks_h, blocks_w = padded_h // 8, padded_w // 8
    blocks = (
        image.squeeze(1)
        .reshape(batch, blocks_h, 8, blocks_w, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch * blocks_h * blocks_w, 8, 8)
        * 255.0
        - 128.0
    )
    matrix = _dct_matrix(image.device, image.dtype)
    frequency = matrix @ blocks @ matrix.transpose(0, 1)
    quality = _uniform(
        batch,
        quality_range[0],
        quality_range[1],
        device=image.device,
        generator=generator,
    )
    scale = torch.where(
        quality < 50,
        5000.0 / quality.clamp_min(1.0),
        200.0 - quality * 2.0,
    )
    quantization = _JPEG_LUMA_QUANT.to(
        device=image.device,
        dtype=image.dtype,
    ).unsqueeze(0) * scale.reshape(batch, 1, 1) / 100.0
    quantization = quantization.clamp_min(1.0).repeat_interleave(
        blocks_h * blocks_w,
        dim=0,
    )
    frequency = (frequency / quantization).round() * quantization
    restored = matrix.transpose(0, 1) @ frequency @ matrix
    restored = (
        restored.reshape(batch, blocks_h, blocks_w, 8, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, padded_h, padded_w)
        .unsqueeze(1)
        + 128.0
    ) / 255.0
    return restored[..., :height, :width].clamp(0.0, 1.0)


def paired_random_crop(
    gt: Tensor,
    lq: Tensor,
    *,
    gt_size: int,
    scale: int,
) -> tuple[Tensor, Tensor]:
    if gt.ndim != 4 or lq.ndim != 4 or gt.shape[0] != lq.shape[0]:
        raise ValueError("GT 与 LQ 必须是相同 batch 的四维张量")
    if gt.shape[-2] < gt_size or gt.shape[-1] < gt_size:
        raise ValueError("GT 尺寸不足，无法进行 paired crop")
    lq_size = gt_size // scale
    if lq.shape[-2] < lq_size or lq.shape[-1] < lq_size:
        raise ValueError("LR 尺寸不足，无法进行 paired crop")
    lq_top = random.randrange(lq.shape[-2] - lq_size + 1)
    lq_left = random.randrange(lq.shape[-1] - lq_size + 1)
    gt_top = lq_top * scale
    gt_left = lq_left * scale
    if (
        lq_top + lq_size > lq.shape[-2]
        or lq_left + lq_size > lq.shape[-1]
    ):
        raise ValueError("退化 LR 尺寸与 GT scale 不匹配")
    gt_crop = gt[..., gt_top : gt_top + gt_size, gt_left : gt_left + gt_size]
    lq_crop = lq[
        ...,
        lq_top : lq_top + lq_size,
        lq_left : lq_left + lq_size,
    ]
    return gt_crop.contiguous(), lq_crop.contiguous()


def degrade_batch(
    gt_source: Tensor,
    config: DegradationConfig,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    config.validate()
    if (
        gt_source.ndim != 4
        or gt_source.shape[1] != 1
        or gt_source.shape[-2] != config.source_crop_size
        or gt_source.shape[-1] != config.source_crop_size
    ):
        raise ValueError(
            "退化输入必须为 "
            f"(B, 1, {config.source_crop_size}, {config.source_crop_size})"
        )
    gt = gt_source
    clean_lq = F.interpolate(
        gt,
        scale_factor=1.0 / config.scale,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    if config.clean_prob >= 1.0:
        quantized = (
            clean_lq * 255.0
        ).round().clamp(0.0, 255.0) / 255.0
        return paired_random_crop(
            gt,
            quantized,
            gt_size=config.gt_size,
            scale=config.scale,
        )
    image = random_blur(
        gt,
        kernel_size=config.blur_kernel_size,
        sigma_range=config.blur_sigma,
        sinc_prob=config.sinc_prob,
        generator=generator,
    )
    image = random_resize(
        image,
        config.resize_prob,
        config.resize_range,
    )
    image = add_random_noise(
        image,
        gaussian_prob=config.gaussian_noise_prob,
        gaussian_range=config.noise_range,
        poisson_range=config.poisson_scale_range,
        generator=generator,
    )
    image = jpeg_luma(image, config.jpeg_range, generator=generator)

    if random.random() < config.second_blur_prob:
        image = random_blur(
            image,
            kernel_size=config.blur_kernel_size2,
            sigma_range=config.blur_sigma2,
            sinc_prob=config.sinc_prob2,
            generator=generator,
        )
    second_target = (
        config.source_crop_size // config.scale,
        config.source_crop_size // config.scale,
    )
    image = random_resize(
        image,
        config.resize_prob2,
        config.resize_range2,
        target_size=second_target,
    )
    image = add_random_noise(
        image,
        gaussian_prob=config.gaussian_noise_prob2,
        gaussian_range=config.noise_range2,
        poisson_range=config.poisson_scale_range2,
        generator=generator,
    )
    final_resize = random.choice((True, False))
    if final_resize:
        image = random_resize(
            image,
            (0.0, 0.0, 1.0),
            (1.0, 1.0),
            target_size=second_target,
        )
        if random.random() < config.final_sinc_prob:
            image = random_blur(
                image,
                kernel_size=config.blur_kernel_size2,
                sigma_range=(0.35, 0.8),
                sinc_prob=1.0,
                generator=generator,
            )
        image = jpeg_luma(image, config.jpeg_range2, generator=generator)
    else:
        image = jpeg_luma(image, config.jpeg_range2, generator=generator)
        image = random_resize(
            image,
            (0.0, 0.0, 1.0),
            (1.0, 1.0),
            target_size=second_target,
        )
        if random.random() < config.final_sinc_prob:
            image = random_blur(
                image,
                kernel_size=config.blur_kernel_size2,
                sigma_range=(0.35, 0.8),
                sinc_prob=1.0,
                generator=generator,
            )
    if config.preserve_dc:
        image = image + (
            clean_lq.mean(dim=(-2, -1), keepdim=True)
            - image.mean(dim=(-2, -1), keepdim=True)
        )
    if config.clean_prob:
        clean_mask = (
            torch.rand(
                image.shape[0],
                device=image.device,
                generator=generator,
            )
            < config.clean_prob
        ).reshape(-1, 1, 1, 1)
        image = torch.where(clean_mask, clean_lq, image)
    image = (image * 255.0).round().clamp(0.0, 255.0) / 255.0
    return paired_random_crop(
        gt,
        image,
        gt_size=config.gt_size,
        scale=config.scale,
    )
