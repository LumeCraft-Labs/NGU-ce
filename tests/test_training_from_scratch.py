from __future__ import annotations

import json
from pathlib import Path
import random
import runpy
from typing import Any

from PIL import Image
import numpy as np
import pytest
import torch
from torch import Tensor, nn

from ngu_pytorch.checkpoint import load_checkpoint
from ngu_pytorch.degradation import DegradationConfig, degrade_batch
from ngu_pytorch.training import create_trainable_model
from ngu_pytorch.training_runtime import (
    LumaPatchDiscriminator,
    is_better_checkpoint,
    laplacian_l1,
    residual_correlation_loss,
    sharpen_selection_score,
    synthetic_step_losses,
    step_response_metrics,
    validation_metrics,
    load_training_state,
)


ROOT = Path(__file__).resolve().parents[1]
TRAIN = runpy.run_path(ROOT / "tools" / "train_from_scratch.py")


def small_degradation() -> DegradationConfig:
    return DegradationConfig(
        source_crop_size=16,
        gt_size=8,
        resize_range=(0.9, 1.1),
        resize_range2=(0.9, 1.1),
        blur_kernel_size=3,
        blur_sigma=(0.2, 0.6),
        blur_kernel_size2=3,
        blur_sigma2=(0.2, 0.4),
    )


def small_config(stage: int) -> Any:
    raw: dict[str, Any] = {
        "model": {
            "mode": "sharp",
            "quality": "very_high",
            "option": 0,
            "seed": 19 + stage,
            "init_gain": 1.0,
        },
        "data": {
            "source_crop_size": 16,
            "gt_size": 8,
            "batch_size": 2,
            "num_workers": 0,
            "hflip": True,
        },
        "training": {
            "total_steps": 2,
            "smoke_steps": 2,
            "evaluation_every": 1,
            "smoke_evaluation_every": 1,
            "save_every": 1,
            "smoke_save_every": 1,
            "learning_rate": 0.0002 if stage == 1 else 0.0001,
            "discriminator_learning_rate": 0.0001,
            "weight_decay": 0.0,
            "betas": [0.9, 0.99],
            "milestones": [1],
            "scheduler_gamma": 0.5,
            "gradient_clip": 1.0,
            "ema_decay": 0.5,
            "log_every": 1,
        },
        "loss": {
            "l1_weight": 1.0,
            "gradient_weight": 0.05,
            "perceptual_weight": 0.1,
            "gan_weight": 0.01,
        },
        "degradation": small_degradation().report(),
        "discriminator": {"base_channels": 4},
        "perceptual": {"layer_weights": [0.1] * 5},
    }
    config_type = TRAIN["StageConfig"]
    return config_type(
        stage=stage,
        path=Path(f"stage{stage}.toml"),
        raw=raw,
        model=raw["model"],
        data=raw["data"],
        training=raw["training"],
        loss=raw["loss"],
        degradation=small_degradation(),
        discriminator=raw["discriminator"],
        perceptual=raw["perceptual"],
    )


def write_image(path: Path, seed: int, size: tuple[int, int]) -> None:
    generator = np.random.default_rng(seed)
    value = generator.integers(0, 256, size=(*size[::-1], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(value, mode="RGB").save(path)


def synthetic_dataset(
    root: Path,
    *,
    train_image_count: int = 5,
    validation_pair_count: int = 3,
) -> tuple[Path, Path, Path]:
    train = root / "train"
    val_hr = root / "val_hr"
    val_lr = root / "val_lr"
    for index in range(train_image_count):
        write_image(train / f"{index:02d}.png", 100 + index, (20, 18))
    for index in range(validation_pair_count):
        name = f"val{index}.png"
        write_image(val_hr / name, 200 + index, (12, 10))
        with Image.open(val_hr / name) as image:
            resized = image.resize((6, 5), Image.Resampling.BICUBIC)
            val_lr.mkdir(parents=True, exist_ok=True)
            resized.save(val_lr / name)
    return train, val_hr, val_lr


def test_fresh_model_uses_catalog_only_and_is_reproducible() -> None:
    first = create_trainable_model(seed=31)
    second = create_trainable_model(seed=31)
    third = create_trainable_model(seed=32)

    assert first.model_id == "sharp_2x_very_high"
    assert len(tuple(first.parameters())) == 18
    assert sum(parameter.numel() for parameter in first.parameters()) == 16657
    assert len(tuple(first.buffers())) == 2
    assert all(
        torch.equal(left, right)
        for left, right in zip(first.parameters(), second.parameters(), strict=True)
    )
    assert any(
        not torch.equal(left, right)
        for left, right in zip(first.parameters(), third.parameters(), strict=True)
    )


def test_degradation_is_reproducible_and_preserves_pair_scale() -> None:
    source = torch.rand(3, 1, 16, 16)
    results: list[tuple[Tensor, Tensor]] = []
    for _ in range(2):
        random.seed(8)
        torch.manual_seed(8)
        generator = torch.Generator().manual_seed(8)
        results.append(
            degrade_batch(
                source,
                small_degradation(),
                generator=generator,
            )
        )

    for left, right in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    gt, lq = results[0]
    assert gt.shape == (3, 1, 8, 8)
    assert lq.shape == (3, 1, 4, 4)
    assert torch.isfinite(gt).all() and torch.isfinite(lq).all()
    assert float(lq.min()) >= 0 and float(lq.max()) <= 1


def test_clean_degradation_preserves_bicubic_target_and_dc() -> None:
    source = torch.rand(3, 1, 16, 16)
    config = DegradationConfig(
        source_crop_size=16,
        gt_size=16,
        blur_kernel_size=3,
        blur_kernel_size2=3,
    )
    clean_config = DegradationConfig(
        **{
            **config.report(),
            "clean_prob": 1.0,
            "preserve_dc": True,
        }
    )
    generator = torch.Generator().manual_seed(4)

    gt, lq = degrade_batch(source, clean_config, generator=generator)

    expected = torch.nn.functional.interpolate(
        source,
        scale_factor=0.5,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    expected = (expected * 255.0).round().clamp(0.0, 255.0) / 255.0
    assert gt.shape == (3, 1, 16, 16)
    assert lq.shape == (3, 1, 8, 8)
    torch.testing.assert_close(gt, source, rtol=0, atol=0)
    torch.testing.assert_close(lq, expected, rtol=0, atol=0)


def test_sharpen_losses_reward_correct_residual_direction() -> None:
    target = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
    correct = target.clone()
    wrong = -target

    assert torch.isclose(
        residual_correlation_loss(correct, target),
        torch.tensor(0.0),
        atol=1e-6,
    )
    assert residual_correlation_loss(wrong, target) > 1.9
    assert laplacian_l1(correct, target) == 0


def test_sharpen_validation_and_selection_score() -> None:
    baseline = torch.zeros(1, 1, 8, 8)
    target = torch.zeros_like(baseline)
    target[..., 4:] = 1.0
    sharp = baseline.clone()
    sharp[..., 4:] = 1.02
    smooth = baseline.clone()
    smooth[..., 4:] = 0.6
    selection = {
        "mode": "sharpen_score",
        "l1_weight": 1.0,
        "target_residual_correlation": 0.75,
        "target_residual_ratio": 1.0,
        "target_edge_slope": 0.82,
        "correlation_weight": 0.03,
        "residual_ratio_weight": 0.03,
        "edge_slope_weight": 0.04,
        "overshoot_weight": 0.04,
    }
    sharp_metrics = validation_metrics(sharp, target, baseline)
    smooth_metrics = validation_metrics(smooth, target, baseline)
    sharp_metrics.update(
        {"edge_slope": 0.9, "overshoot": 0.02, "undershoot": 0.0}
    )
    smooth_metrics.update(
        {"edge_slope": 0.4, "overshoot": 0.0, "undershoot": 0.0}
    )

    assert sharp_metrics["residual_corr"] > 0.99
    assert sharp_metrics["residual_ratio"] > smooth_metrics["residual_ratio"]
    assert (
        sharpen_selection_score(sharp_metrics, selection)
        < sharpen_selection_score(smooth_metrics, selection)
    )
    assert is_better_checkpoint(sharp_metrics, smooth_metrics, selection)
    assert step_response_metrics(torch.nn.Identity())["edge_slope"] >= 0
    step_losses = synthetic_step_losses(torch.nn.Identity())
    assert all(torch.isfinite(value) for value in step_losses.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_noninteger_cuda_resize_stays_finite() -> None:
    random.seed(2026)
    torch.manual_seed(2026)
    generator = torch.Generator(device="cuda").manual_seed(2026)
    config = DegradationConfig()
    for _ in range(4):
        source = torch.rand(2, 1, 400, 400, device="cuda")
        gt, lq = degrade_batch(source, config, generator=generator)
        assert torch.isfinite(gt).all() and torch.isfinite(lq).all()


def test_discriminator_has_finite_gradients() -> None:
    discriminator = LumaPatchDiscriminator(base_channels=4)
    source = torch.rand(2, 1, 32, 32, requires_grad=True)

    loss = discriminator(source).square().mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in discriminator.parameters()
    )
    with pytest.raises(ValueError, match="空间尺寸"):
        discriminator(torch.rand(1, 1, 8, 8))


def test_from_scratch_configs_match_two_stage_scope() -> None:
    stage1 = TRAIN["load_stage_config"](
        ROOT / "configs" / "train_from_scratch_stage1.toml",
        1,
    )
    stage2 = TRAIN["load_stage_config"](
        ROOT / "configs" / "train_from_scratch_stage2.toml",
        2,
    )
    sharpen = TRAIN["load_stage_config"](
        ROOT / "configs" / "train_sharpen_finetune.toml",
        1,
    )

    assert stage1.training["total_steps"] == 10000
    assert stage2.training["total_steps"] == 8000
    assert stage1.training["smoke_steps"] == 300
    assert stage2.training["smoke_steps"] == 300
    assert stage1.training["learning_rate"] == 0.00002
    assert stage2.training["learning_rate"] == 0.000001
    assert stage1.training["evaluation_every"] == 1000
    assert stage2.training["evaluation_every"] == 1000
    assert stage1.degradation.clean_prob == 0.25
    assert stage2.degradation.clean_prob == 0.25
    assert stage1.degradation.preserve_dc
    assert stage2.degradation.preserve_dc
    assert stage2.loss["perceptual_weight"] == 0.02
    assert stage2.loss["gan_weight"] == 0.001
    assert stage1.model["mode"] == stage2.model["mode"] == "sharp"
    assert stage1.model["quality"] == stage2.model["quality"] == "very_high"
    assert stage1.model["option"] == stage2.model["option"] == 0
    assert sharpen.training["reset_best"] is True
    assert sharpen.training["smoke_steps"] == 10300
    assert sharpen.training["total_steps"] == 18500
    assert sharpen.degradation.clean_prob == 1.0
    assert sharpen.loss["sharpen_target_scale"] > 1.0
    assert sharpen.loss["synthetic_step_slope_weight"] > 0
    assert sharpen.loss["synthetic_step_ringing_weight"] > 0
    assert sharpen.raw["selection"]["mode"] == "sharpen_score"


@pytest.mark.parametrize("image_count", (1, 3, 5, 7, 37))
def test_dataset_coverage_is_independent_of_dataset_size(
    image_count: int,
) -> None:
    coverage = TRAIN["dataset_coverage"](
        image_count,
        set(range(image_count)),
    )

    assert coverage == {
        "available_png_count": image_count,
        "selected_png_count": image_count,
        "used_png_count": image_count,
    }
    with pytest.raises(RuntimeError, match="缺失"):
        TRAIN["dataset_coverage"](
            image_count,
            set(range(image_count - 1)) if image_count > 1 else set(),
        )


@pytest.mark.parametrize(
    ("requested_steps", "image_count", "batch_size", "expected"),
    (
        (2, 1, 2, 2),
        (2, 3, 2, 2),
        (2, 5, 2, 3),
        (4, 7, 2, 4),
        (10, 37, 8, 10),
    ),
)
def test_total_steps_covers_arbitrary_dataset_sizes(
    requested_steps: int,
    image_count: int,
    batch_size: int,
    expected: int,
) -> None:
    config = small_config(1)
    data = dict(config.data)
    data["batch_size"] = batch_size
    adjusted = type(config)(
        stage=config.stage,
        path=config.path,
        raw=config.raw,
        model=config.model,
        data=data,
        training=config.training,
        loss=config.loss,
        degradation=config.degradation,
        discriminator=config.discriminator,
        perceptual=config.perceptual,
    )

    assert TRAIN["total_steps"](
        adjusted,
        smoke=True,
        explicit_steps=requested_steps,
        image_count=image_count,
    ) == expected


def test_stage1_and_stage2_smoke_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyPerceptualLoss(nn.Module):
        def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
            return torch.nn.functional.l1_loss(prediction, target)

    class DummyDiscriminator(nn.Module):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1)

        def forward(self, source: Tensor) -> Tensor:
            return self.conv(source)

    monkeypatch.setitem(
        TRAIN["train_stage"].__globals__,
        "VGGLumaPerceptualLoss",
        lambda *_args, **_kwargs: DummyPerceptualLoss(),
    )
    monkeypatch.setitem(
        TRAIN["train_stage"].__globals__,
        "LumaPatchDiscriminator",
        DummyDiscriminator,
    )
    train_image_count = 5
    validation_pair_count = 3
    train, val_hr, val_lr = synthetic_dataset(
        tmp_path,
        train_image_count=train_image_count,
        validation_pair_count=validation_pair_count,
    )
    output_prefix = tmp_path / "outputs" / "model"
    report_dir = tmp_path / "artifacts"

    stage1 = TRAIN["train_stage"](
        small_config(1),
        dataset_root=train,
        validation_hr=val_hr,
        validation_lr=val_lr,
        output=Path(f"{output_prefix}_stage1_smoke.pth"),
        state_path=Path(f"{output_prefix}_stage1_smoke.training.pth"),
        report_path=report_dir / "stage1.json",
        sample_dir=report_dir / "stage1_samples",
        smoke=True,
        explicit_steps=2,
        device=torch.device("cpu"),
        num_workers=0,
        overwrite=False,
        resume=None,
        initialize_stage1_from=None,
        initialize_stage2_from=None,
        previous_stage_state=None,
        learning_rate_override=None,
    )
    stage1_state = load_training_state(stage1.training_state)
    assert stage1_state["teacher_used"] is False
    assert stage1_state["stage"] == 1
    stage1_report = json.loads(stage1.report.read_text(encoding="utf-8"))
    assert stage1_report["dataset"]["available_png_count"] == train_image_count
    assert stage1_report["dataset"]["selected_png_count"] == train_image_count
    assert stage1_report["dataset"]["used_png_count"] == train_image_count
    assert stage1_report["dataset"]["validation_count"] == validation_pair_count
    stage1_steps = stage1_report["training"]["steps"]

    stage1_resumed = TRAIN["train_stage"](
        small_config(1),
        dataset_root=train,
        validation_hr=val_hr,
        validation_lr=val_lr,
        output=Path(f"{output_prefix}_stage1_resumed.pth"),
        state_path=stage1.training_state,
        report_path=report_dir / "stage1-resumed.json",
        sample_dir=report_dir / "stage1_resumed_samples",
        smoke=True,
        explicit_steps=stage1_steps + 1,
        device=torch.device("cpu"),
        num_workers=0,
        overwrite=False,
        resume=stage1.training_state,
        initialize_stage1_from=None,
        initialize_stage2_from=None,
        previous_stage_state=None,
        learning_rate_override=None,
    )
    resumed_state = load_training_state(stage1_resumed.training_state)
    assert resumed_state["step"] == stage1_steps + 1
    resumed_batch = min(
        train_image_count,
        int(small_config(1).data["batch_size"]),
    )
    assert resumed_state["training_sample_count"] == (
        stage1_state["training_sample_count"] + resumed_batch
    )

    stage2 = TRAIN["train_stage"](
        small_config(2),
        dataset_root=train,
        validation_hr=val_hr,
        validation_lr=val_lr,
        output=Path(f"{output_prefix}_stage2_smoke.pth"),
        state_path=Path(f"{output_prefix}_stage2_smoke.training.pth"),
        report_path=report_dir / "stage2.json",
        sample_dir=report_dir / "stage2_samples",
        smoke=True,
        explicit_steps=2,
        device=torch.device("cpu"),
        num_workers=0,
        overwrite=False,
        resume=None,
        initialize_stage1_from=None,
        initialize_stage2_from=None,
        previous_stage_state=stage1_resumed.training_state,
        learning_rate_override=None,
    )

    restored = load_checkpoint(stage2.checkpoint)
    output = restored(torch.rand(1, 1, 4, 4))
    assert output.shape == (1, 1, 8, 8)
    assert torch.isfinite(output).all()
    state = load_training_state(stage2.training_state)
    assert state["teacher_used"] is False
    assert state["stage"] == 2
    assert "discriminator" in state
    report = json.loads(stage2.report.read_text(encoding="utf-8"))
    assert report["dataset"]["available_png_count"] == train_image_count
    assert report["dataset"]["selected_png_count"] == train_image_count
    assert report["dataset"]["used_png_count"] == train_image_count
    assert report["dataset"]["validation_count"] == validation_pair_count
    assert report["initial_from"] == str(stage1_resumed.training_state)
    assert report["metrics"]["loss_history"]
