#!/usr/bin/env python3
"""NGU CPU 参考值与 CUDA FP32/FP16 对拍。"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any

import torch

from ngu_pytorch.catalog import ModelSpec, QUALITIES, load_catalog
from ngu_pytorch.model import NGU2x


FP32_ATOL = 2e-5
FP32_RTOL = 2e-5
FP16_ATOL = 3e-3
FP16_RTOL = 3e-3


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def configure_full_fp32_precision() -> None:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def source_tensor(batch: int, height: int, width: int) -> torch.Tensor:
    y = torch.arange(height, dtype=torch.float32).reshape(1, 1, height, 1)
    x = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
    pattern = ((x * 0.137 + y * 0.071) % 1.7) - 0.35
    return pattern.expand(batch, 1, height, width).contiguous()


def compare(
    reference: torch.Tensor,
    actual: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    actual_cpu = actual.to(device="cpu", dtype=torch.float32)
    difference = (actual_cpu - reference).abs()
    scale = atol + rtol * reference.abs()
    return {
        "max_abs": float(difference.max()),
        "max_rel": float((difference / reference.abs().clamp_min(1e-12)).max()),
        "max_allowed_at_peak": float(scale.max()),
        "finite": bool(torch.isfinite(actual_cpu).all()),
        "shape": list(actual.shape),
        "passed": bool(torch.isfinite(actual_cpu).all() and (difference <= scale).all()),
    }


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": torch.cuda.device_count(),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(
            torch.backends.cuda.matmul.allow_tf32
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def selected_specs(quality: str) -> tuple[ModelSpec, ...]:
    """按质量档返回待验证的全部原生 2× 模型。"""
    catalog = load_catalog()
    specs = catalog.models if quality == "all" else catalog.quality_models(quality)
    return tuple(specs)


def selection_report(
    specs: tuple[ModelSpec, ...],
    quality: str,
) -> dict[str, Any]:
    quality_counts = Counter(spec.quality for spec in specs)
    mode_counts = Counter(spec.mode for spec in specs)
    return {
        "quality": quality,
        "model_count": len(specs),
        "quality_counts": {
            name: quality_counts.get(name, 0) for name in QUALITIES
        },
        "mode_counts": dict(sorted(mode_counts.items())),
        "model_ids": [spec.id for spec in specs],
    }


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=Path("weights/fp32"),
        help="FP32 权重档目录",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("artifacts/cuda-report.json"),
        help="CUDA 验证报告输出路径",
    )
    parser.add_argument("--batch", type=int, default=1, help="测试 batch")
    parser.add_argument("--height", type=int, default=17, help="测试输入高度")
    parser.add_argument("--width", type=int, default=31, help="测试输入宽度")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "both"),
        default="both",
        help="验证精度；both 同时验证 FP32 与 PyTorch 原生 FP16",
    )
    parser.add_argument(
        "--quality",
        choices=("all", *QUALITIES),
        default="all",
        help="验证质量档；默认验证全部 72 个模型",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="CUDA 不可用时返回失败状态码",
    )
    args = parser.parse_args(argv)
    configure_full_fp32_precision()
    metadata = environment()
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": metadata,
        "input": {
            "batch": args.batch,
            "height": args.height,
            "width": args.width,
        },
        "models": [],
        "status": "pending",
    }
    if args.batch <= 0 or args.height <= 0 or args.width <= 0:
        parser.error("batch/height/width 必须为正数")
    specs = selected_specs(args.quality)
    selection = selection_report(specs, args.quality)
    if not torch.cuda.is_available():
        report["status"] = "skipped_no_cuda"
        report["message"] = "CUDA 不可用，本次未执行验证"
        report["selection"] = selection
        report["tolerances"] = {
            "fp32": {"atol": FP32_ATOL, "rtol": FP32_RTOL},
            "fp16": {"atol": FP16_ATOL, "rtol": FP16_RTOL},
        }
        write_report(args.report, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2 if args.require_cuda else 0

    metadata["cuda_device"] = torch.cuda.get_device_name(0)
    metadata["cuda_capability"] = list(torch.cuda.get_device_capability(0))
    source32 = source_tensor(args.batch, args.height, args.width)
    source16 = source32.to(torch.float16).to(torch.float32)
    precisions = ("fp32", "fp16") if args.precision == "both" else (args.precision,)
    report["selection"] = selection
    report["precisions"] = list(precisions)
    report["tolerances"] = {
        "fp32": {"atol": FP32_ATOL, "rtol": FP32_RTOL},
        "fp16": {"atol": FP16_ATOL, "rtol": FP16_RTOL},
    }
    report["status"] = "running"
    write_report(args.report, report)
    all_passed = True
    with torch.inference_mode():
        for spec in specs:
            model = NGU2x.from_model(args.weights_root, spec).cpu().eval()
            item: dict[str, Any] = {
                "id": spec.id,
                "mode": spec.mode,
                "quality": spec.quality,
                "option": spec.option,
                "stage_count": len(spec.stages),
                "precision": {},
            }
            if "fp32" in precisions:
                reference = model.strict_forward(source32)
                actual = model.to("cuda")(source32.to("cuda"))
                torch.cuda.synchronize()
                result = compare(
                    reference,
                    actual,
                    atol=FP32_ATOL,
                    rtol=FP32_RTOL,
                )
                item["precision"]["fp32"] = result
                all_passed &= result["passed"]
                model.to("cpu")
                del actual
            if "fp16" in precisions:
                reference_model = NGU2x.from_model(args.weights_root, spec).cpu().eval()
                reference = reference_model.strict_forward(source16)
                cuda_model = reference_model.to(
                    device="cuda",
                    dtype=torch.float16,
                )
                actual = cuda_model(source16.to(device="cuda", dtype=torch.float16))
                torch.cuda.synchronize()
                result = compare(
                    reference,
                    actual,
                    atol=FP16_ATOL,
                    rtol=FP16_RTOL,
                )
                item["precision"]["fp16"] = result
                all_passed &= result["passed"]
                del cuda_model, actual, reference_model
            report["models"].append(item)
            del model, reference
            write_report(args.report, report)
            torch.cuda.empty_cache()
    report["verified_model_count"] = len(report["models"])
    failed_model_ids = [
        model["id"]
        for model in report["models"]
        if any(
            not result["passed"]
            for result in model["precision"].values()
        )
    ]
    report["summary"] = {
        "selected_model_count": len(specs),
        "verified_model_count": len(report["models"]),
        "passed_model_count": len(report["models"]) - len(failed_model_ids),
        "failed_model_ids": failed_model_ids,
    }
    report["status"] = "passed" if all_passed else "failed"
    write_report(args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

