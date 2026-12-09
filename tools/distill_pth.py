#!/usr/bin/env python3
"""从冻结 NGU pth 教师模型蒸馏相同结构的学生模型。"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import sys
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from ngu_pytorch.checkpoint import load_checkpoint, save_checkpoint
from ngu_pytorch.training import clone_trainable_student


BT709_LUMA = (0.2126, 0.7152, 0.0722)


class ShuffledPathSampler:
    def __init__(self, paths: Sequence[Path], seed: int) -> None:
        if not paths:
            raise ValueError("训练图像列表不能为空")
        self.paths = tuple(paths)
        self.random = random.Random(seed)
        self.used_paths: set[Path] = set()
        self.sample_count = 0
        self.completed_epochs = 0
        self._order: list[Path] = []
        self._position = 0

    def _refill(self) -> None:
        self._order = list(self.paths)
        self.random.shuffle(self._order)
        self._position = 0

    def sample(self, count: int) -> list[Path]:
        if count <= 0:
            raise ValueError("采样数量必须为正数")
        sampled: list[Path] = []
        while len(sampled) < count:
            if self._position >= len(self._order):
                self._refill()
            take = min(count - len(sampled), len(self._order) - self._position)
            batch = self._order[self._position : self._position + take]
            sampled.extend(batch)
            self._position += take
            if self._position == len(self._order):
                self.completed_epochs += 1
        self.used_paths.update(sampled)
        self.sample_count += len(sampled)
        return sampled


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def configure_reproducible_cuda(seed: int) -> None:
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


def png_files(root: Path) -> list[Path]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"图像目录不存在：{root}")
    paths = sorted(root.rglob("*.png"))
    if not paths:
        raise ValueError(f"目录中没有 PNG 图像：{root}")
    return paths


class LumaCropper:
    def __init__(self, seed: int, cache_size: int = 64) -> None:
        self.random = random.Random(seed)
        self.cache_size = cache_size
        self.cache: OrderedDict[Path, Tensor] = OrderedDict()

    def image(self, path: Path) -> Tensor:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "缺少 Pillow；请安装训练可选依赖：uv sync --extra train"
            ) from exc
        cached = self.cache.get(path)
        if cached is not None:
            self.cache.move_to_end(path)
            return cached
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        luma = torch.empty((1, rgb_tensor.shape[1], rgb_tensor.shape[2]))
        luma[0] = (
            rgb_tensor[0] * BT709_LUMA[0]
            + rgb_tensor[1] * BT709_LUMA[1]
            + rgb_tensor[2] * BT709_LUMA[2]
        ) / 255.0
        self.cache[path] = luma
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return luma

    def crop(self, path: Path, crop_size: int) -> Tensor:
        image = self.image(path)
        _, height, width = image.shape
        if height < crop_size or width < crop_size:
            raise ValueError(
                f"图像小于 crop_size={crop_size}：{path} "
                f"({width}×{height})"
            )
        y = self.random.randrange(height - crop_size + 1)
        x = self.random.randrange(width - crop_size + 1)
        crop = image[:, y : y + crop_size, x : x + crop_size].clone()
        if self.random.random() < 0.5:
            crop = crop.flip(-1)
        if self.random.random() < 0.5:
            crop = crop.flip(-2)
        return crop

    def lr_batch(
        self,
        paths: Sequence[Path],
        hr_crop_size: int,
        downsample: str,
    ) -> Tensor:
        crops = [self.crop(path, hr_crop_size) for path in paths]
        high = torch.stack(crops)
        return F.interpolate(
            high,
            scale_factor=0.5,
            mode=downsample,
            align_corners=False,
            antialias=True,
        )

    def direct_lr_batch(
        self,
        paths: Sequence[Path],
        sample_count: int,
        lr_crop_size: int,
    ) -> Tensor:
        crops = [
            self.crop(self.random.choice(paths), lr_crop_size)
            for _ in range(sample_count)
        ]
        return torch.stack(crops)


def evaluate(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    sources: Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    teacher.eval()
    student.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(sources), batch_size):
            source = sources[start : start + batch_size].to(device)
            target = teacher(source)
            actual = student(source)
            losses.extend(
                (
                    (actual - target).abs()
                    .reshape(actual.shape[0], -1)
                    .mean(dim=1)
                    .cpu()
                    .tolist()
                )
            )
    return float(sum(losses) / len(losses))


def limit_paths(
    paths: list[Path],
    maximum: int,
    seed: int,
) -> list[Path]:
    if maximum <= 0 or len(paths) <= maximum:
        return paths
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:maximum])


def resolve_training_steps(
    requested_steps: int,
    image_count: int,
    batch_size: int,
) -> int:
    minimum_steps = (image_count + batch_size - 1) // batch_size
    return max(requested_steps, minimum_steps)


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def run_distillation(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.steps <= 0 or args.batch_size <= 0 or args.hr_crop_size <= 0:
        raise ValueError("steps、batch_size 与 hr_crop_size 必须为正数")
    if args.hr_crop_size % 2:
        raise ValueError("hr_crop_size 必须为偶数")
    if (
        args.validation_samples <= 0
        or args.eval_every <= 0
    ):
        raise ValueError("validation_samples 与 eval_every 必须为正数")
    if args.cache_size < 0 or args.max_images < 0:
        raise ValueError("cache_size 与 max_images 不能为负数")
    if (
        args.learning_rate <= 0
        or args.weight_decay < 0
        or args.gradient_clip <= 0
    ):
        raise ValueError("学习率与梯度裁剪必须为正数，weight_decay 不能为负数")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"拒绝覆盖已有学生 checkpoint：{args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但 torch.cuda.is_available() 为 False")

    configure_reproducible_cuda(args.seed)
    teacher = load_checkpoint(args.teacher).to(device).eval()
    teacher.requires_grad_(False)
    student = clone_trainable_student(
        teacher.cpu(),
        seed=args.seed,
        init_gain=args.init_gain,
    ).to(device)
    teacher.to(device)
    student_parameter_count = sum(
        parameter.numel() for parameter in student.parameters()
    )
    train_paths = limit_paths(
        png_files(args.dataset),
        args.max_images,
        args.seed,
    )
    training_steps = resolve_training_steps(
        args.steps,
        len(train_paths),
        args.batch_size,
    )
    validation_dir = args.validation_lr
    if validation_dir is None:
        validation_paths = train_paths
        validation_crop_size = args.hr_crop_size // 2
        validation_from_hr = True
    else:
        validation_paths = png_files(validation_dir)
        validation_crop_size = args.hr_crop_size // 2
        validation_from_hr = False
    training_cropper = LumaCropper(args.seed, args.cache_size)
    validation_cropper = LumaCropper(args.seed + 1, args.cache_size)
    training_sampler = ShuffledPathSampler(train_paths, args.seed)
    if validation_from_hr:
        validation_paths_sampled = [
            validation_cropper.random.choice(validation_paths)
            for _ in range(args.validation_samples)
        ]
        validation_source = validation_cropper.lr_batch(
            validation_paths_sampled,
            args.hr_crop_size,
            args.downsample,
        )
    else:
        validation_source = validation_cropper.direct_lr_batch(
            validation_paths,
            args.validation_samples,
            validation_crop_size,
        )

    initial_validation_loss = evaluate(
        teacher,
        student,
        validation_source,
        device,
        args.batch_size,
    )
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_validation_loss = initial_validation_loss
    best_state = {
        name: value.detach().cpu().clone()
        for name, value in student.state_dict().items()
    }
    training_losses: list[float] = []
    checkpoints: list[dict[str, Any]] = []
    for step in range(1, training_steps + 1):
        batch_paths = training_sampler.sample(args.batch_size)
        source = training_cropper.lr_batch(
            batch_paths,
            args.hr_crop_size,
            args.downsample,
        ).to(device)
        with torch.no_grad():
            target = teacher(source)
        student.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.l1_loss(student(source), target)
        loss_value = float(loss.detach().cpu())
        if not np.isfinite(loss_value):
            raise RuntimeError(f"第 {step} 步出现非有限 loss：{loss_value}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            args.gradient_clip,
        )
        optimizer.step()
        training_losses.append(loss_value)
        if step % args.eval_every == 0 or step == training_steps:
            validation_loss = evaluate(
                teacher,
                student,
                validation_source,
                device,
                args.batch_size,
            )
            checkpoints.append({"step": step, "validation_l1": validation_loss})
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in student.state_dict().items()
                }
            print(
                json.dumps(
                    {
                        "step": step,
                        "training_l1": loss_value,
                        "validation_l1": validation_loss,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    student.cpu().load_state_dict(best_state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    saved = save_checkpoint(student, args.output)
    improvement = initial_validation_loss - best_validation_loss
    status = "passed" if improvement > 0 else "completed_no_improvement"
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "teacher": str(args.teacher.resolve()),
        "student": str(saved),
        "dataset": {
            "path": str(args.dataset.resolve()),
            "available_png_count": len(png_files(args.dataset)),
            "selected_png_count": len(train_paths),
            "used_png_count": len(training_sampler.used_paths),
            "training_sample_count": training_sampler.sample_count,
            "completed_shuffle_epochs": training_sampler.completed_epochs,
            "validation_lr_path": (
                str(validation_dir.resolve()) if validation_dir is not None else None
            ),
            "validation_uses_hr_downsample": validation_from_hr,
        },
        "training": {
            "seed": args.seed,
            "requested_steps": args.steps,
            "steps": training_steps,
            "batch_size": args.batch_size,
            "hr_crop_size": args.hr_crop_size,
            "validation_samples": args.validation_samples,
            "max_images": args.max_images,
            "cache_size": args.cache_size,
            "downsample": args.downsample,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip": args.gradient_clip,
            "init_gain": args.init_gain,
            "student_parameter_count": student_parameter_count,
        },
        "metrics": {
            "initial_validation_l1": initial_validation_loss,
            "best_validation_l1": best_validation_loss,
            "absolute_improvement": improvement,
            "relative_improvement": (
                improvement / initial_validation_loss
                if initial_validation_loss > 0
                else 0.0
            ),
            "first_training_l1": training_losses[0],
            "last_training_l1": training_losses[-1],
            "history": checkpoints,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
        },
    }
    write_report(args.report, report)
    if args.require_improvement and improvement <= 0:
        return 1, report
    return 0, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="冻结教师 PTH checkpoint")
    parser.add_argument("--dataset", type=Path, required=True, help="HR PNG 目录")
    parser.add_argument("--validation-lr", type=Path, help="可选的 LR PNG 验证目录")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/NGU_ce_distilled_test.pth"),
        help="学生 checkpoint 输出路径",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("artifacts/distill-report.json"),
        help="JSON 训练报告路径",
    )
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="目标训练步数；不足以遍历选定图片时会自动延长",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hr-crop-size", type=int, default=128)
    parser.add_argument("--validation-samples", type=int, default=32)
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="训练最多选择的图片数；0 表示使用全部图片",
    )
    parser.add_argument("--cache-size", type=int, default=64)
    parser.add_argument(
        "--downsample",
        choices=("bicubic", "bilinear"),
        default="bicubic",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--init-gain", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖同名学生 checkpoint",
    )
    parser.add_argument(
        "--require-improvement",
        action="store_true",
        help="验证 L1 未改善时返回非零状态码",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code, report = run_distillation(args)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"蒸馏失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
