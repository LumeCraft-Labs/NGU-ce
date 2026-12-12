#!/usr/bin/env python3
"""从随机初始化训练并验证 NGU 2× luma 模型。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import sys
import tomllib
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ngu_pytorch.checkpoint import save_checkpoint
from ngu_pytorch.degradation import DegradationConfig, degrade_batch
from ngu_pytorch.ops import baseline_2x
from ngu_pytorch.training import create_trainable_model
from ngu_pytorch.training_data import (
    LumaTrainingDataset,
    LumaValidationDataset,
    paired_png_paths,
    png_paths,
    seed_worker,
)
from ngu_pytorch.training_runtime import (
    LumaPatchDiscriminator,
    ModelEMA,
    VGGLumaPerceptualLoss,
    gradient_l1,
    is_better_checkpoint,
    laplacian_l1,
    load_training_state,
    residual_correlation_loss,
    save_training_state,
    sharpen_selection_score,
    step_response_metrics,
    synthetic_step_losses,
    validation_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1_CONFIG = ROOT / "configs" / "train_from_scratch_stage1.toml"
DEFAULT_STAGE2_CONFIG = ROOT / "configs" / "train_from_scratch_stage2.toml"
TRAINING_STATE_FORMAT = "ngu-from-scratch-training-state"
TRAINING_STATE_VERSION = 1


@dataclass(frozen=True)
class StageResult:
    stage: int
    checkpoint: Path
    training_state: Path
    report: Path


@dataclass(frozen=True)
class StageConfig:
    stage: int
    path: Path
    raw: dict[str, Any]
    model: dict[str, Any]
    data: dict[str, Any]
    training: dict[str, Any]
    loss: dict[str, Any]
    degradation: DegradationConfig
    discriminator: dict[str, Any]
    perceptual: dict[str, Any]


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def load_stage_config(path: Path, stage: int) -> StageConfig:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    model = dict(raw.get("model", {}))
    data = dict(raw.get("data", {}))
    training = dict(raw.get("training", {}))
    loss = dict(raw.get("loss", {}))
    degradation_raw = dict(raw.get("degradation", {}))
    for name in (
        "resize_prob",
        "resize_range",
        "noise_range",
        "poisson_scale_range",
        "jpeg_range",
        "resize_prob2",
        "resize_range2",
        "noise_range2",
        "poisson_scale_range2",
        "jpeg_range2",
        "blur_sigma",
        "blur_sigma2",
    ):
        if name in degradation_raw:
            degradation_raw[name] = tuple(degradation_raw[name])
    degradation = DegradationConfig(**degradation_raw)
    degradation.validate()
    if (model.get("mode"), model.get("quality"), model.get("option")) != (
        "sharp",
        "very_high",
        0,
    ):
        model_id = (
            f"{model.get('mode')}_2x_{model.get('quality')}"
            f"_option{int(model.get('option', 0)):02d}"
        )
        raise ValueError(f"本计划目前只支持 sharp very_high option 0，实际为 {model_id}")
    if data["source_crop_size"] != degradation.source_crop_size:
        raise ValueError("data.source_crop_size 与 degradation 不一致")
    if data["gt_size"] != degradation.gt_size:
        raise ValueError("data.gt_size 与 degradation 不一致")
    return StageConfig(
        stage=stage,
        path=path.resolve(),
        raw=raw,
        model=model,
        data=data,
        training=training,
        loss=loss,
        degradation=degradation,
        discriminator=dict(raw.get("discriminator", {})),
        perceptual=dict(raw.get("perceptual", {})),
    )


def configure_reproducible_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def make_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但 torch.cuda.is_available() 为 False")
    return device


def make_data_loader(
    paths: Sequence[Path],
    config: StageConfig,
    *,
    seed: int,
) -> tuple[DataLoader[tuple[Tensor, int]], torch.Generator]:
    generator = torch.Generator().manual_seed(seed)
    dataset = LumaTrainingDataset(
        paths,
        source_crop_size=int(config.data["source_crop_size"]),
        hflip=bool(config.data["hflip"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config.data["batch_size"]),
        shuffle=True,
        num_workers=int(config.data["num_workers"]),
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=True,
        persistent_workers=bool(config.data["num_workers"]),
    )
    return loader, generator


def cycle_batches(
    loader: DataLoader[tuple[Tensor, int]],
) -> Iterator[tuple[Tensor, Tensor]]:
    while True:
        for batch in loader:
            yield batch


def stage_paths(
    output_prefix: Path,
    report_dir: Path,
    stage: int,
    smoke: bool,
) -> tuple[Path, Path, Path, Path]:
    suffix = f"_stage{stage}" + ("_smoke" if smoke else "")
    checkpoint = Path(f"{output_prefix}{suffix}.pth")
    state = Path(f"{output_prefix}{suffix}.training.pth")
    report = report_dir / f"from_scratch_stage{stage}{'_smoke' if smoke else ''}.json"
    samples = (
        report_dir
        / f"from_scratch_stage{stage}{'_smoke' if smoke else ''}_samples"
    )
    return checkpoint, state, report, samples


def total_steps(
    config: StageConfig,
    *,
    smoke: bool,
    explicit_steps: int | None,
    image_count: int,
) -> int:
    if explicit_steps is not None:
        requested = explicit_steps
    else:
        key = "smoke_steps" if smoke else "total_steps"
        requested = int(config.training[key])
    if requested <= 0:
        raise ValueError("训练步数必须为正数")
    minimum = math.ceil(image_count / int(config.data["batch_size"]))
    return max(requested, minimum)


def dataset_coverage(
    image_count: int,
    used_indices: set[int] | Sequence[int],
) -> dict[str, int]:
    if image_count <= 0:
        raise ValueError("训练图片数量必须为正数")
    expected = set(range(image_count))
    used = set(int(index) for index in used_indices)
    missing = expected - used
    unknown = used - expected
    if missing or unknown:
        raise RuntimeError(
            "训练未覆盖全部图片："
            f"使用 {len(used)}/{image_count}，"
            f"缺失 {len(missing)}，越界 {len(unknown)}"
        )
    return {
        "available_png_count": image_count,
        "selected_png_count": image_count,
        "used_png_count": len(used),
    }


def prepare_output(
    path: Path,
    *,
    overwrite: bool,
) -> Path:
    destination = path.expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"拒绝覆盖已有输出：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def save_luma_png(tensor: Tensor, destination: Path) -> None:
    image = (
        tensor.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .squeeze()
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="L").save(destination)


def evaluate_ema(
    ema: ModelEMA,
    validation: LumaValidationDataset,
    device: torch.device,
    sample_dir: Path,
) -> dict[str, float]:
    ema.model.eval()
    totals: dict[str, float] = {}
    with torch.inference_mode():
        for index in range(len(validation)):
            gt, lq, name = validation[index]
            gt = gt.unsqueeze(0).to(device)
            lq = lq.unsqueeze(0).to(device)
            prediction = ema.model(lq)
            if prediction.shape != gt.shape:
                raise RuntimeError(
                    f"验证输出形状不匹配：{name} "
                    f"{tuple(prediction.shape)} != {tuple(gt.shape)}"
                )
            if not bool(torch.isfinite(prediction).all()):
                raise RuntimeError(f"验证输出包含非有限值：{name}")
            baseline = baseline_2x(lq)
            metrics = validation_metrics(prediction, gt, baseline)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
            if index < 3:
                save_luma_png(
                    prediction[0],
                    sample_dir / f"{index:02d}_{Path(name).stem}_prediction.png",
                )
    metrics = {
        key: value / len(validation)
        for key, value in totals.items()
    }
    metrics.update(step_response_metrics(ema.model))
    return metrics


def rng_payload() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    payload: dict[str, Any] = {
        "python": json.dumps(random.getstate(), ensure_ascii=False),
        "numpy_keys": torch.from_numpy(numpy_state[1].copy()),
        "numpy_position": int(numpy_state[2]),
        "numpy_has_gauss": float(numpy_state[3]),
        "numpy_cached_gaussian": float(numpy_state[4]),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    return payload


def _nested_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value


def restore_rng(payload: dict[str, Any]) -> None:
    random.setstate(_nested_tuple(json.loads(payload["python"])))
    np.random.set_state(
        (
            "MT19937",
            payload["numpy_keys"].to(torch.int64).cpu().numpy().astype(np.uint32),
            int(payload["numpy_position"]),
            int(payload["numpy_has_gauss"]),
            float(payload["numpy_cached_gaussian"]),
        )
    )
    torch.set_rng_state(payload["torch"])
    if "cuda" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda"])


def prepare_training_components(
    config: StageConfig,
    device: torch.device,
) -> tuple[nn.Module, ModelEMA, torch.optim.Optimizer, torch.optim.lr_scheduler.MultiStepLR]:
    model = create_trainable_model(
        mode=config.model["mode"],
        quality=config.model["quality"],
        option=int(config.model["option"]),
        seed=int(config.model["seed"]),
        init_gain=float(config.model["init_gain"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.training["learning_rate"]),
        betas=tuple(config.training["betas"]),
        weight_decay=float(config.training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.training["milestones"]),
        gamma=float(config.training["scheduler_gamma"]),
    )
    ema = ModelEMA(model, float(config.training["ema_decay"]))
    ema.model.to(device)
    return model, ema, optimizer, scheduler


def apply_resume_state(
    state: dict[str, Any],
    *,
    stage: int,
    model: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    discriminator: LumaPatchDiscriminator | None = None,
    discriminator_optimizer: torch.optim.Optimizer | None = None,
) -> int:
    if int(state["stage"]) != stage:
        raise ValueError(f"训练状态 stage={state['stage']} 与请求 stage={stage} 不匹配")
    model.load_state_dict(state["model"], strict=True)
    ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if discriminator is not None:
        discriminator.load_state_dict(state["discriminator"], strict=True)
        if discriminator_optimizer is None:
            raise ValueError("恢复判别器时必须提供 optimizer")
        discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
    restore_rng(state["rng"])
    return int(state["step"])


def train_stage(
    config: StageConfig,
    *,
    dataset_root: Path,
    validation_hr: Path,
    validation_lr: Path,
    output: Path,
    state_path: Path,
    report_path: Path,
    sample_dir: Path,
    smoke: bool,
    explicit_steps: int | None,
    device: torch.device,
    num_workers: int | None,
    overwrite: bool,
    resume: Path | None,
    initialize_stage1_from: Path | None,
    initialize_stage2_from: Path | None,
    previous_stage_state: Path | None,
    learning_rate_override: float | None,
) -> StageResult:
    if sum(
        source is not None
        for source in (
            resume,
            initialize_stage1_from,
            initialize_stage2_from,
            previous_stage_state,
        )
    ) > 1:
        raise ValueError("resume、best EMA 初始化与前一阶段初始化不能同时使用")
    stage_seed = int(config.model["seed"])
    configure_reproducible_training(stage_seed)
    image_paths = png_paths(dataset_root)
    validation = LumaValidationDataset(
        paired_png_paths(validation_hr, validation_lr)
    )
    requested_steps = total_steps(
        config,
        smoke=smoke,
        explicit_steps=explicit_steps,
        image_count=len(image_paths),
    )
    if num_workers is not None:
        config_data = dict(config.data)
        config_data["num_workers"] = num_workers
        config = StageConfig(
            stage=config.stage,
            path=config.path,
            raw=config.raw,
            model=config.model,
            data=config_data,
            training=config.training,
            loss=config.loss,
            degradation=config.degradation,
            discriminator=config.discriminator,
            perceptual=config.perceptual,
        )
    loader, data_generator = make_data_loader(
        image_paths,
        config,
        seed=stage_seed,
    )
    batches = cycle_batches(loader)
    degradation_generator = torch.Generator(device=device).manual_seed(
        stage_seed + 10
    )

    model, ema, optimizer, scheduler = prepare_training_components(
        config,
        device,
    )
    if learning_rate_override is not None:
        if learning_rate_override <= 0:
            raise ValueError("learning_rate_override 必须为正数")
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate_override
        scheduler.base_lrs = [
            learning_rate_override for _ in scheduler.base_lrs
        ]
    discriminator: LumaPatchDiscriminator | None = None
    discriminator_optimizer: torch.optim.Optimizer | None = None
    perceptual: VGGLumaPerceptualLoss | None = None
    if config.stage == 2:
        discriminator = LumaPatchDiscriminator(
            base_channels=int(config.discriminator["base_channels"]),
        ).to(device)
        discriminator_optimizer = torch.optim.Adam(
            discriminator.parameters(),
            lr=float(config.training["discriminator_learning_rate"]),
            betas=tuple(config.training["betas"]),
            weight_decay=float(config.training["weight_decay"]),
        )
        perceptual = VGGLumaPerceptualLoss(
            tuple(float(value) for value in config.perceptual["layer_weights"])
        ).to(device)

    used_indices: set[int] = set()
    start_step = 0
    initial_from: str | None = None
    resumed_state: dict[str, Any] | None = None
    if resume is not None:
        resume_state = load_training_state(resume)
        resumed_state = resume_state
        start_step = apply_resume_state(
            resume_state,
            stage=config.stage,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            discriminator=discriminator,
            discriminator_optimizer=discriminator_optimizer,
        )
        used_indices.update(int(index) for index in resume_state.get("used_indices", ()))
        data_generator.set_state(resume_state["data_generator_state"])
        degradation_generator.set_state(resume_state["degradation_generator_state"])
        initial_from = str(Path(resume).resolve())
    elif initialize_stage1_from is not None or initialize_stage2_from is not None:
        initialization_path = (
            initialize_stage1_from
            if initialize_stage1_from is not None
            else initialize_stage2_from
        )
        if initialization_path is None:
            raise RuntimeError("初始化路径缺失")
        initialization = load_training_state(initialization_path)
        resumed_state = initialization
        if int(initialization["stage"]) != config.stage:
            raise ValueError(
                f"best EMA 初始化 state 的阶段必须为 {config.stage}"
            )
        best_ema = initialization.get("best_ema", initialization["ema"])
        model.load_state_dict(best_ema, strict=True)
        ema.load_state_dict(best_ema)
        start_step = int(initialization["step"])
        used_indices.update(
            int(index) for index in initialization.get("used_indices", ())
        )
        data_generator.set_state(initialization["data_generator_state"])
        degradation_generator.set_state(
            initialization["degradation_generator_state"]
        )
        restore_rng(initialization["rng"])
        initial_from = str(Path(initialization_path).resolve())
        scheduler.last_epoch = start_step
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
    elif previous_stage_state is not None:
        previous = load_training_state(previous_stage_state)
        expected_stage = config.stage - 1
        if int(previous["stage"]) != expected_stage:
            raise ValueError(
                f"Stage {config.stage} 必须从 Stage {expected_stage} 状态初始化"
            )
        stage1_ema = previous.get("best_ema", previous["ema"])
        model.load_state_dict(stage1_ema, strict=True)
        ema.load_state_dict(stage1_ema)
        initial_from = str(Path(previous_stage_state).resolve())

    if start_step > requested_steps:
        raise ValueError(
            f"resume step {start_step} 已超过目标步数 {requested_steps}"
        )

    state_destination = state_path.expanduser().resolve()
    report_destination = report_path.expanduser().resolve()
    output_destination = output.expanduser().resolve()
    for destination, label in (
        (state_destination, "训练状态"),
        (report_destination, "训练报告"),
        (output_destination, "学生 PTH"),
    ):
        allow_existing_state = (
            destination == state_destination
            and (
                resume is not None
                and destination == Path(resume).expanduser().resolve()
                or (initialize_stage1_from is not None or initialize_stage2_from is not None)
                and destination
                == Path(
                    initialize_stage1_from or initialize_stage2_from
                ).expanduser().resolve()
            )
        )
        if destination.exists() and not overwrite and not allow_existing_state:
            raise FileExistsError(f"拒绝覆盖已有{label}：{destination}")

    sample_dir = sample_dir.expanduser().resolve()
    initial_metrics = evaluate_ema(ema, validation, device, sample_dir)
    selection = dict(config.raw.get("selection", {"mode": "l1"}))
    reset_best = bool(config.training.get("reset_best", False))
    if resumed_state is not None:
        if reset_best and resume is None:
            best_metrics = initial_metrics
            best_ema_state = ema.state_dict()
            loss_history = []
            metric_history = []
            sample_count = 0
            used_indices.clear()
        else:
            best_metrics = dict(resumed_state.get("best_metrics", initial_metrics))
            best_ema_state = resumed_state.get("best_ema", ema.state_dict())
            loss_history = list(resumed_state.get("loss_history", ()))
            metric_history = list(resumed_state.get("metric_history", ()))
            sample_count = int(resumed_state.get("training_sample_count", 0))
            initial_metrics = dict(
                resumed_state.get("initial_metrics", initial_metrics)
            )
    else:
        best_metrics = initial_metrics
        best_ema_state = ema.state_dict()
        loss_history = []
        metric_history = []
        sample_count = 0
    evaluation_every = int(
        config.training[
            "smoke_evaluation_every" if smoke else "evaluation_every"
        ]
    )
    save_every = int(
        config.training["smoke_save_every" if smoke else "save_every"]
    )
    for step in range(start_step + 1, requested_steps + 1):
        source, indices = next(batches)
        used_indices.update(int(index) for index in indices.tolist())
        gt, lq = degrade_batch(
            source.to(device=device, non_blocking=True),
            config.degradation,
            generator=degradation_generator,
        )
        sample_count += len(source)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(lq)
        sharpen_target_scale = float(
            config.loss.get("sharpen_target_scale", 1.0)
        )
        baseline = baseline_2x(lq)
        target = baseline + sharpen_target_scale * (gt - baseline)
        target_residual = target - baseline
        prediction_residual = prediction - baseline
        l1 = F.l1_loss(prediction, target)
        edge = gradient_l1(prediction, target)
        total = (
            float(config.loss["l1_weight"]) * l1
            + float(config.loss["gradient_weight"]) * edge
        )
        metrics: dict[str, float] = {
            "l1": float(l1.detach().cpu()),
            "gradient_l1": float(edge.detach().cpu()),
        }
        residual_weight = float(config.loss.get("residual_weight", 0.0))
        residual_correlation_weight = float(
            config.loss.get("residual_correlation_weight", 0.0)
        )
        laplacian_weight = float(config.loss.get("laplacian_weight", 0.0))
        if residual_weight:
            residual = F.l1_loss(prediction_residual, target_residual)
            total = total + residual_weight * residual
            metrics["residual_l1"] = float(residual.detach().cpu())
        if residual_correlation_weight:
            correlation = residual_correlation_loss(
                prediction_residual,
                target_residual,
            )
            total = total + residual_correlation_weight * correlation
            metrics["residual_correlation_loss"] = float(
                correlation.detach().cpu()
            )
        if laplacian_weight:
            laplacian = laplacian_l1(prediction, target)
            total = total + laplacian_weight * laplacian
            metrics["laplacian_l1"] = float(laplacian.detach().cpu())
        step_weights = {
            "synthetic_step_l1": float(
                config.loss.get("synthetic_step_weight", 0.0)
            ),
            "synthetic_step_slope": float(
                config.loss.get("synthetic_step_slope_weight", 0.0)
            ),
            "synthetic_step_ringing": float(
                config.loss.get("synthetic_step_ringing_weight", 0.0)
            ),
        }
        if any(step_weights.values()):
            step_losses = synthetic_step_losses(
                model,
                target_slope=float(
                    config.loss.get("synthetic_step_target_slope", 0.84)
                ),
                minimum=float(
                    config.loss.get("synthetic_step_minimum", 0.05)
                ),
                maximum=float(
                    config.loss.get("synthetic_step_maximum", 0.95)
                ),
            )
            for name, weight in step_weights.items():
                if weight:
                    value = step_losses[name]
                    total = total + weight * value
                    metrics[name] = float(value.detach().cpu())
        if config.stage == 2:
            if discriminator is None or discriminator_optimizer is None or perceptual is None:
                raise RuntimeError("Stage 2 训练组件未初始化")
            for parameter in discriminator.parameters():
                parameter.requires_grad = False
            perceptual_loss = perceptual(
                prediction.clamp(0.0, 1.0),
                gt.clamp(0.0, 1.0),
            )
            fake_prediction = discriminator(prediction.clamp(0.0, 1.0))
            gan_loss = F.binary_cross_entropy_with_logits(
                fake_prediction,
                torch.ones_like(fake_prediction),
            )
            total = (
                total
                + float(config.loss["perceptual_weight"]) * perceptual_loss
                + float(config.loss["gan_weight"]) * gan_loss
            )
            metrics["perceptual"] = float(perceptual_loss.detach().cpu())
            metrics["gan"] = float(gan_loss.detach().cpu())
        loss_value = float(total.detach().cpu())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Stage {config.stage} step {step} 出现非有限 loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(config.training["gradient_clip"]),
        )
        optimizer.step()
        scheduler.step()
        ema.update(model)

        if config.stage == 2 and discriminator is not None:
            for parameter in discriminator.parameters():
                parameter.requires_grad = True
            discriminator_optimizer.zero_grad(set_to_none=True)
            real_prediction = discriminator(gt)
            real_loss = F.binary_cross_entropy_with_logits(
                real_prediction,
                torch.ones_like(real_prediction),
            )
            fake_prediction = discriminator(prediction.detach().clamp(0.0, 1.0))
            fake_loss = F.binary_cross_entropy_with_logits(
                fake_prediction,
                torch.zeros_like(fake_prediction),
            )
            discriminator_loss = (real_loss + fake_loss) * 0.5
            discriminator_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                discriminator.parameters(),
                float(config.training["gradient_clip"]),
            )
            discriminator_optimizer.step()
            metrics["discriminator"] = float(discriminator_loss.detach().cpu())

        if step % int(config.training.get("log_every", 10)) == 0 or step == 1:
            record = {
                "step": step,
                "loss_total": loss_value,
                **metrics,
            }
            loss_history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)

        if step % evaluation_every == 0 or step == requested_steps:
            current_metrics = evaluate_ema(
                ema,
                validation,
                device,
                sample_dir,
            )
            if selection.get("mode") == "sharpen_score":
                current_metrics["selection_score"] = sharpen_selection_score(
                    current_metrics,
                    selection,
                )
            metric_record = {"step": step, **current_metrics}
            metric_history.append(metric_record)
            print(
                json.dumps(
                    {
                        "step": step,
                        "validation": current_metrics,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if is_better_checkpoint(current_metrics, best_metrics, selection):
                best_metrics = current_metrics
                best_ema_state = ema.state_dict()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "new_best_selection": best_metrics["l1"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        if step % save_every == 0 or step == requested_steps:
            training_state: dict[str, Any] = {
                "format": TRAINING_STATE_FORMAT,
                "version": TRAINING_STATE_VERSION,
                "stage": config.stage,
                "teacher_used": False,
                "model_id": model.model_id,
                "step": step,
                "target_steps": requested_steps,
                "model": {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                "ema": {
                    name: value.detach().cpu().clone()
                    for name, value in ema.model.state_dict().items()
                },
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "used_indices": sorted(used_indices),
                "training_sample_count": sample_count,
                "initial_metrics": initial_metrics,
                "best_metrics": best_metrics,
                "best_ema": best_ema_state,
                "selection": selection,
                "loss_history": loss_history,
                "metric_history": metric_history,
                "data_generator_state": data_generator.get_state(),
                "degradation_generator_state": degradation_generator.get_state(),
                "rng": rng_payload(),
                "initial_from": initial_from,
                "config": config.raw,
            }
            if discriminator is not None and discriminator_optimizer is not None:
                training_state["discriminator"] = {
                    name: value.detach().cpu().clone()
                    for name, value in discriminator.state_dict().items()
                }
                training_state["discriminator_optimizer"] = (
                    discriminator_optimizer.state_dict()
                )
            save_training_state(
                state_destination,
                training_state,
                overwrite=True,
            )

    coverage = dataset_coverage(len(image_paths), used_indices)
    ema.load_state_dict(best_ema_state)
    output = prepare_output(output_destination, overwrite=overwrite)
    if output.exists():
        output.unlink()
    checkpoint = save_checkpoint(ema.model, output)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "stage": config.stage,
        "smoke": smoke,
        "teacher_used": False,
        "model_id": model.model_id,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": str(checkpoint),
        "training_state": str(state_destination),
        "config_path": str(config.path),
        "initial_from": initial_from,
        "dataset": {
            "path": str(dataset_root.resolve()),
            **coverage,
            "training_sample_count": sample_count,
            "completed_full_epochs": (
                sample_count / len(image_paths)
            ),
            "validation_count": len(validation),
            "validation_hr_path": str(validation_hr.resolve()),
            "validation_lr_path": str(validation_lr.resolve()),
        },
        "training": {
            "seed": stage_seed,
            "requested_steps": requested_steps,
            "steps": requested_steps,
            "batch_size": int(config.data["batch_size"]),
            "source_crop_size": int(config.data["source_crop_size"]),
            "gt_size": int(config.data["gt_size"]),
            "device": str(device),
            "selection": selection,
            "learning_rate": float(
                optimizer.param_groups[0]["lr"]
            ),
            "discriminator_learning_rate": (
                float(discriminator_optimizer.param_groups[0]["lr"])
                if discriminator_optimizer is not None
                else None
            ),
            "degradation": config.degradation.report(),
            "loss": config.loss,
        },
        "metrics": {
            "initial_validation": initial_metrics,
            "best_validation": best_metrics,
            "selection": selection,
            "history": metric_history,
            "loss_history": loss_history,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "cuda_device": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
    }
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return StageResult(
        stage=config.stage,
        checkpoint=checkpoint,
        training_state=state_destination,
        report=report_destination,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("1", "2", "both"),
        default="both",
        help="训练 Stage 1、Stage 2 或两阶段串行训练",
    )
    parser.add_argument(
        "--stage1-config",
        type=Path,
        default=DEFAULT_STAGE1_CONFIG,
    )
    parser.add_argument(
        "--stage2-config",
        type=Path,
        default=DEFAULT_STAGE2_CONFIG,
    )
    parser.add_argument("--dataset", type=Path, required=True, help="HR PNG 训练目录")
    parser.add_argument("--validation-hr", type=Path, required=True)
    parser.add_argument("--validation-lr", type=Path, required=True)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("outputs/NGU_ce_Sharp_vhigh_x2_from_scratch"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("artifacts"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--stage1-learning-rate", type=float)
    parser.add_argument("--stage2-learning-rate", type=float)
    parser.add_argument("--stage1-steps", type=int)
    parser.add_argument("--stage2-steps", type=int)
    parser.add_argument("--resume-stage1", type=Path)
    parser.add_argument("--resume-stage2", type=Path)
    parser.add_argument(
        "--initialize-stage1-from",
        type=Path,
        help="从指定 Stage 1 best EMA 重新建立 optimizer，并从其 step 继续",
    )
    parser.add_argument(
        "--initialize-stage2-from",
        type=Path,
        help="从指定 Stage 2 best EMA 重建 G/D optimizer，并从其 step 继续",
    )
    parser.add_argument(
        "--stage1-state",
        type=Path,
        help="单独运行 Stage 2 时，作为来源的本次 Stage 1 training state",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="执行配置中的短 smoke 步数，而不是正式 10K/8K",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    try:
        device = make_device(args.device)
        stage1_result: StageResult | None = None
        if args.stage in ("1", "both"):
            stage1_config = load_stage_config(args.stage1_config, 1)
            paths = stage_paths(
                args.output_prefix,
                args.report_dir,
                1,
                args.smoke,
            )
            stage1_result = train_stage(
                stage1_config,
                dataset_root=args.dataset,
                validation_hr=args.validation_hr,
                validation_lr=args.validation_lr,
                output=paths[0],
                state_path=paths[1],
                report_path=paths[2],
                sample_dir=paths[3],
                smoke=args.smoke,
                explicit_steps=args.stage1_steps,
                device=device,
                num_workers=args.num_workers,
                overwrite=args.overwrite,
                resume=args.resume_stage1,
                initialize_stage1_from=args.initialize_stage1_from,
                initialize_stage2_from=None,
                previous_stage_state=None,
                learning_rate_override=args.stage1_learning_rate,
            )
        if args.stage in ("2", "both"):
            stage2_config = load_stage_config(args.stage2_config, 2)
            previous = (
                stage1_result.training_state
                if stage1_result is not None
                else args.stage1_state
            )
            if (
                previous is None
                and args.resume_stage2 is None
                and args.initialize_stage2_from is None
            ):
                raise ValueError(
                    "单独运行 Stage 2 需要 --stage1-state、"
                    "--resume-stage2 或 --initialize-stage2-from"
                )
            paths = stage_paths(
                args.output_prefix,
                args.report_dir,
                2,
                args.smoke,
            )
            train_stage(
                stage2_config,
                dataset_root=args.dataset,
                validation_hr=args.validation_hr,
                validation_lr=args.validation_lr,
                output=paths[0],
                state_path=paths[1],
                report_path=paths[2],
                sample_dir=paths[3],
                smoke=args.smoke,
                explicit_steps=args.stage2_steps,
                device=device,
                num_workers=args.num_workers,
                overwrite=args.overwrite,
                resume=args.resume_stage2,
                initialize_stage1_from=None,
                initialize_stage2_from=args.initialize_stage2_from,
                previous_stage_state=previous if args.resume_stage2 is None else None,
                learning_rate_override=args.stage2_learning_rate,
            )
        return 0
    except (FileExistsError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"从零训练失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
