"""从零训练共享的 EMA、loss、判别器与指标。"""
from __future__ import annotations

from copy import deepcopy
import pickle
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay 必须位于 [0, 1)")
        self.model = deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            value.copy_(
                value.detach() * self.decay
                + source[name].detach() * (1.0 - self.decay)
            )

    def state_dict(self) -> dict[str, Tensor]:
        return {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        self.model.load_state_dict(state, strict=True)


class LumaPatchDiscriminator(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        channels = (
            1,
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            1,
        )
        layers: list[nn.Module] = []
        for index in range(4):
            layer = nn.Conv2d(
                channels[index],
                channels[index + 1],
                kernel_size=4,
                stride=2,
                padding=1,
            )
            layers.append(nn.utils.spectral_norm(layer))
            if index:
                layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(
            nn.utils.spectral_norm(
                nn.Conv2d(
                    channels[-2],
                    channels[-1],
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
            )
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, source: Tensor) -> Tensor:
        if source.ndim != 4 or source.shape[1] != 1:
            raise ValueError("luma 判别器输入必须为 (B, 1, H, W)")
        if min(source.shape[-2:]) < 16:
            raise ValueError("luma 判别器输入空间尺寸不能小于 16")
        return self.layers(source)


class VGGLumaPerceptualLoss(nn.Module):
    _feature_layers = (3, 8, 17, 26, 35)

    def __init__(
        self,
        weights: tuple[float, ...] = (0.1, 0.1, 1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        try:
            from torchvision.models import VGG19_Weights, vgg19
        except ImportError as exc:
            raise RuntimeError(
                "Stage 2 需要 torchvision；请执行 uv sync --extra train"
            ) from exc
        if len(weights) != len(self._feature_layers):
            raise ValueError("VGG 层权重数量与特征层不匹配")
        self.layer_weights = weights
        self.features = nn.Sequential(
            *list(
                vgg19(
                    weights=VGG19_Weights.DEFAULT,
                ).features.children()
            )[: self._feature_layers[-1] + 1]
        ).eval()
        self.requires_grad_(False)
        self.register_buffer(
            "mean",
            torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1),
            persistent=False,
        )

    def _features(self, luma: Tensor) -> tuple[Tensor, ...]:
        value = luma.expand(-1, 3, -1, -1)
        value = (value - self.mean) / self.std
        captured: list[Tensor] = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in self._feature_layers:
                captured.append(value)
        return tuple(captured)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if min(prediction.shape[-2:]) < 16 or min(target.shape[-2:]) < 16:
            raise ValueError("VGG perceptual 输入空间尺寸不能小于 16")
        prediction_features = self._features(prediction)
        target_features = self._features(target)
        return sum(
            weight * F.l1_loss(actual, expected)
            for weight, actual, expected in zip(
                self.layer_weights,
                prediction_features,
                target_features,
                strict=True,
            )
        )


def gradient_l1(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("梯度 loss 的输入与目标形状不一致")
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    return (
        F.l1_loss(pred_x, target_x)
        + F.l1_loss(pred_y, target_y)
    ) * 0.5


def validation_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError("验证图像形状不匹配")
    difference = prediction.to(torch.float32) - target.to(torch.float32)
    mse = difference.square().mean().clamp_min(1e-12)
    psnr = -10.0 * torch.log10(mse)
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(prediction, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(target, 11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(prediction.square(), 11, stride=1, padding=5) - mu_x.square()
    sigma_y = F.avg_pool2d(target.square(), 11, stride=1, padding=5) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, 11, stride=1, padding=5) - mu_x * mu_y
    ssim = (
        (2 * mu_x * mu_y + c1)
        * (2 * sigma_xy + c2)
        / (
            (mu_x.square() + mu_y.square() + c1)
            * (sigma_x + sigma_y + c2)
        )
    ).mean()
    return {
        "l1": float(difference.abs().mean().cpu()),
        "gradient_l1": float(gradient_l1(prediction, target).detach().cpu()),
        "psnr": float(psnr.detach().cpu()),
        "ssim": float(ssim.detach().cpu()),
    }


def save_training_state(
    path: str | Path,
    state: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    destination = Path(path).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"拒绝覆盖训练状态：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        delete=False,
        suffix=".tmp",
    ) as file:
        temporary = Path(file.name)
        torch.save(state, file)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_training_state(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        state = torch.load(source, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"无法加载训练状态：{source}") from exc
    if (
        not isinstance(state, dict)
        or state.get("format") != "ngu-from-scratch-training-state"
        or state.get("version") != 1
        or state.get("teacher_used") is not False
    ):
        raise ValueError(f"不是受支持的从零训练状态：{source}")
    return state
