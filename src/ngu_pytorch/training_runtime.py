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


def laplacian_l1(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("Laplacian loss 的输入与目标形状不一致")
    kernel = prediction.new_tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    ).reshape(1, 1, 3, 3)
    prediction_laplacian = F.conv2d(
        F.pad(prediction, (1, 1, 1, 1), mode="replicate"),
        kernel,
    )
    target_laplacian = F.conv2d(
        F.pad(target, (1, 1, 1, 1), mode="replicate"),
        kernel,
    )
    return F.l1_loss(prediction_laplacian, target_laplacian)


def residual_correlation_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("residual correlation loss 的输入与目标形状不一致")
    prediction_centered = prediction - prediction.mean(
        dim=(-2, -1),
        keepdim=True,
    )
    target_centered = target - target.mean(
        dim=(-2, -1),
        keepdim=True,
    )
    numerator = (prediction_centered * target_centered).sum(
        dim=(-2, -1),
    )
    denominator = (
        prediction_centered.square().sum(dim=(-2, -1)).sqrt()
        * target_centered.square().sum(dim=(-2, -1)).sqrt()
    ).clamp_min(1e-6)
    return (1.0 - numerator / denominator).mean()


def validation_metrics(
    prediction: Tensor,
    target: Tensor,
    baseline: Tensor | None = None,
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError("验证图像形状不匹配")
    if baseline is not None and baseline.shape != target.shape:
        raise ValueError("验证 baseline 形状不匹配")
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
    metrics = {
        "l1": float(difference.abs().mean().cpu()),
        "gradient_l1": float(gradient_l1(prediction, target).detach().cpu()),
        "psnr": float(psnr.detach().cpu()),
        "ssim": float(ssim.detach().cpu()),
        "laplacian_rms": float(
            F.conv2d(
                F.pad(prediction, (1, 1, 1, 1), mode="replicate"),
                prediction.new_tensor(
                    [
                        [0.0, 1.0, 0.0],
                        [1.0, -4.0, 1.0],
                        [0.0, 1.0, 0.0],
                    ]
                ).reshape(1, 1, 3, 3),
            ).square().mean().sqrt().detach().cpu()
        ),
    }
    if baseline is not None:
        residual = prediction - baseline
        oracle = target - baseline
        residual_centered = residual - residual.mean()
        oracle_centered = oracle - oracle.mean()
        correlation = (
            (residual_centered * oracle_centered).sum()
            / (
                residual_centered.square().sum().sqrt()
                * oracle_centered.square().sum().sqrt()
            ).clamp_min(1e-12)
        )
        residual_rms = residual.square().mean().sqrt()
        oracle_rms = oracle.square().mean().sqrt().clamp_min(1e-12)
        metrics.update(
            {
                "residual_l1": float((residual - oracle).abs().mean().cpu()),
                "residual_corr": float(correlation.cpu()),
                "residual_rms": float(residual_rms.cpu()),
                "oracle_residual_rms": float(oracle_rms.cpu()),
                "residual_ratio": float((residual_rms / oracle_rms).cpu()),
                "gradient_ratio": float(
                    (
                        gradient_energy(prediction)
                        / gradient_energy(target).clamp_min(1e-12)
                    ).cpu()
                ),
            }
        )
    return metrics


def gradient_energy(image: Tensor) -> Tensor:
    dx = image[..., 1:] - image[..., :-1]
    dy = image[..., 1:, :] - image[..., :-1, :]
    return (dx.square().mean() + dy.square().mean()).sqrt()


def step_response_metrics(model: nn.Module) -> dict[str, float]:
    tensor = next(model.parameters(), None)
    if tensor is None:
        tensor = next(model.buffers(), None)
    device = tensor.device if tensor is not None else torch.device("cpu")
    dtype = tensor.dtype if tensor is not None else torch.float32
    source = torch.full(
        (1, 1, 64, 64),
        0.1,
        device=device,
        dtype=dtype,
    )
    source[..., 32:] = 0.9
    with torch.inference_mode():
        output = model(source)
    center_y = output.shape[-2] // 2
    center_x = output.shape[-1] // 2
    row = output[0, 0, center_y, center_x - 10 : center_x + 10].to(
        torch.float32
    )
    return {
        "edge_slope": float((row[1:] - row[:-1]).abs().max().cpu()),
        "overshoot": float((row.max() - 0.9).clamp_min(0.0).cpu()),
        "undershoot": float((0.1 - row.min()).clamp_min(0.0).cpu()),
    }


def synthetic_step_losses(
    model: nn.Module,
    *,
    target_slope: float = 0.84,
    minimum: float = 0.05,
    maximum: float = 0.95,
) -> dict[str, Tensor]:
    tensor = next(model.parameters(), None)
    if tensor is None:
        tensor = next(model.buffers(), None)
    device = tensor.device if tensor is not None else torch.device("cpu")
    dtype = tensor.dtype if tensor is not None else torch.float32
    source = torch.full(
        (1, 1, 64, 64),
        0.1,
        device=device,
        dtype=dtype,
    )
    source[..., 32:] = 0.9
    prediction = model(source)
    target = torch.full(
        prediction.shape,
        0.1,
        device=device,
        dtype=dtype,
    )
    target[..., target.shape[-1] // 2 :] = 0.9
    slope = (prediction[..., 1:] - prediction[..., :-1]).abs().max()
    return {
        "synthetic_step_l1": F.l1_loss(prediction, target),
        "synthetic_step_slope": (
            F.relu(slope.new_tensor(target_slope) - slope).square()
        ),
        "synthetic_step_ringing": (
            F.relu(slope.new_tensor(minimum) - prediction).square().mean()
            + F.relu(prediction - slope.new_tensor(maximum)).square().mean()
        ),
    }


def sharpen_selection_score(
    metrics: dict[str, float],
    config: dict[str, Any],
) -> float:
    target_correlation = float(config.get("target_residual_correlation", 0.75))
    target_ratio = float(config.get("target_residual_ratio", 1.0))
    target_slope = float(config.get("target_edge_slope", 0.82))
    return (
        float(config.get("l1_weight", 1.0)) * metrics["l1"]
        + float(config.get("correlation_weight", 0.02))
        * max(0.0, target_correlation - metrics["residual_corr"])
        + float(config.get("residual_ratio_weight", 0.02))
        * abs(metrics["residual_ratio"] - target_ratio)
        + float(config.get("edge_slope_weight", 0.02))
        * max(0.0, target_slope - metrics["edge_slope"])
        + float(config.get("overshoot_weight", 0.02))
        * (metrics["overshoot"] + metrics["undershoot"])
    )


def is_better_checkpoint(
    current: dict[str, float],
    best: dict[str, float],
    selection: dict[str, Any] | None,
) -> bool:
    if not selection or selection.get("mode", "l1") == "l1":
        return current["l1"] < best["l1"]
    if selection["mode"] == "sharpen_score":
        if "residual_corr" not in current or "residual_corr" not in best:
            return False
        return sharpen_selection_score(current, selection) < (
            sharpen_selection_score(best, selection)
        )
    raise ValueError(f"未知 checkpoint 选择模式：{selection.get('mode')}")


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
