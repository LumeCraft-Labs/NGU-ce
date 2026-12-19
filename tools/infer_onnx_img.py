#!/usr/bin/env python3
"""用 NGU ONNX 对 PNG/JPEG 图像做推理。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import (
    InvalidArgument,
    RuntimeException,
)
from PIL import Image, ImageOps


LUMA_WEIGHTS = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt601": (0.2990, 0.5870, 0.1140),
}
INPUT_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
}
OUTPUT_EXTENSIONS = {
    "JPEG": (".jpg", ".jpeg"),
    "PNG": (".png",),
}
IMAGE_SUFFIXES = frozenset(
    suffix
    for suffixes in OUTPUT_EXTENSIONS.values()
    for suffix in suffixes
)


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def bilinear_resize(
    source: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """按半像素中心规则执行 float32 bilinear resize。"""
    if source.ndim not in (2, 3):
        raise ValueError("bilinear 输入必须为 (H, W) 或 (H, W, C)")
    if source.shape[0] <= 0 or source.shape[1] <= 0:
        raise ValueError("bilinear 源尺寸必须为正数")
    if height <= 0 or width <= 0:
        raise ValueError("bilinear 目标尺寸必须为正数")
    source = np.asarray(source, dtype=np.float32)
    source_height, source_width = source.shape[:2]
    if (source_height, source_width) == (height, width):
        return source

    source_x = (
        (np.arange(width, dtype=np.float32) + 0.5)
        * (source_width / width)
        - 0.5
    )
    x0 = np.floor(source_x).astype(np.int64)
    x1 = np.minimum(x0 + 1, source_width - 1)
    x0 = np.clip(x0, 0, source_width - 1)
    x_weight = source_x - np.floor(source_x)
    if source.ndim == 3:
        x_weight = x_weight[:, np.newaxis]

    output = np.empty((height, width, *source.shape[2:]), dtype=np.float32)
    for output_y in range(height):
        source_y = (
            (output_y + 0.5) * (source_height / height) - 0.5
        )
        y0 = int(np.floor(source_y))
        y1 = min(y0 + 1, source_height - 1)
        y0 = min(max(y0, 0), source_height - 1)
        y_weight = np.float32(source_y - np.floor(source_y))
        row0 = (
            source[y0, x0] * (1.0 - x_weight)
            + source[y0, x1] * x_weight
        )
        if y0 == y1:
            output[output_y] = row0
            continue
        row1 = (
            source[y1, x0] * (1.0 - x_weight)
            + source[y1, x1] * x_weight
        )
        output[output_y] = row0 * (1.0 - y_weight) + row1 * y_weight
    return output


def rgb_to_yuv(
    rgb: np.ndarray,
    matrix: str,
) -> tuple[np.ndarray, np.ndarray]:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB 输入必须为 (H, W, 3)")
    try:
        kr, kg, kb = LUMA_WEIGHTS[matrix]
    except KeyError as exc:
        raise ValueError(f"不支持的 YUV 矩阵：{matrix}") from exc
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    y = red * kr + green * kg + blue * kb
    uv = np.empty((*y.shape, 2), dtype=np.float32)
    uv[..., 0] = (blue - y) / (2.0 * (1.0 - kb))
    uv[..., 1] = (red - y) / (2.0 * (1.0 - kr))
    return np.ascontiguousarray(y, dtype=np.float32), uv


def yuv_to_rgb(
    y: np.ndarray,
    uv: np.ndarray,
    matrix: str,
) -> np.ndarray:
    if y.ndim != 2 or uv.shape != (*y.shape, 2):
        raise ValueError("Y/UV 输出形状不匹配")
    try:
        kr, kg, kb = LUMA_WEIGHTS[matrix]
    except KeyError as exc:
        raise ValueError(f"不支持的 YUV 矩阵：{matrix}") from exc
    red_delta = 2.0 * (1.0 - kr) * uv[..., 1]
    blue_delta = 2.0 * (1.0 - kb) * uv[..., 0]
    rgb = np.empty((*y.shape, 3), dtype=np.float32)
    rgb[..., 0] = y + red_delta
    rgb[..., 2] = y + blue_delta
    rgb[..., 1] = y - (kr * red_delta + kb * blue_delta) / kg
    return rgb


def resolve_providers(provider: str) -> list[str]:
    available = set(ort.get_available_providers())
    if provider == "cpu":
        if "CPUExecutionProvider" not in available:
            raise RuntimeError("onnxruntime 缺少 CPUExecutionProvider")
        return ["CPUExecutionProvider"]
    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "当前 onnxruntime 未提供 CUDAExecutionProvider；"
                "NVIDIA GPU 请安装 infer-cuda 可选依赖"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if provider == "dml":
        if "DmlExecutionProvider" not in available:
            raise RuntimeError(
                "当前 onnxruntime 未提供 DmlExecutionProvider；"
                "Windows 请安装 infer-dml 可选依赖"
            )
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_session(
    model: Path,
    provider: str,
    threads: int,
) -> ort.InferenceSession:
    if threads < 0:
        raise ValueError("--threads 不能为负数")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    if threads:
        options.intra_op_num_threads = threads
    try:
        return ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=resolve_providers(provider),
        )
    except (InvalidArgument, RuntimeException) as exc:
        raise RuntimeError(f"无法加载 ONNX 模型：{model}") from exc


def _fixed_dimension(dimension: int | str | None) -> int | None:
    return dimension if isinstance(dimension, int) else None


def validate_model_io(
    session: ort.InferenceSession,
    height: int,
    width: int,
) -> tuple[str, str, np.dtype[Any]]:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("推理脚本只支持单输入、单输出的 NGU luma ONNX")
    input_meta = inputs[0]
    output_meta = outputs[0]
    if len(input_meta.shape) != 4:
        raise ValueError(f"ONNX 输入形状无效：{input_meta.shape}")
    try:
        dtype = np.dtype(INPUT_DTYPES[input_meta.type])
    except KeyError as exc:
        raise ValueError(f"ONNX 输入 dtype 不支持：{input_meta.type}") from exc
    if output_meta.type != input_meta.type:
        raise ValueError(
            f"ONNX 输入/输出 dtype 不匹配："
            f"{input_meta.type}/{output_meta.type}"
        )

    batch = _fixed_dimension(input_meta.shape[0])
    channels = _fixed_dimension(input_meta.shape[1])
    fixed_height = _fixed_dimension(input_meta.shape[2])
    fixed_width = _fixed_dimension(input_meta.shape[3])
    if batch not in (None, 1) or channels not in (None, 1):
        raise ValueError(
            f"ONNX 必须使用单图、单通道 luma 输入：{input_meta.shape}"
        )
    if (
        (fixed_height is not None and fixed_height != height)
        or (fixed_width is not None and fixed_width != width)
    ):
        raise ValueError(
            f"固定输入尺寸不匹配：模型 {fixed_height}×{fixed_width}，"
            f"图像 {height}×{width}"
        )
    if len(output_meta.shape) != 4:
        raise ValueError(f"ONNX 输出形状无效：{output_meta.shape}")
    return input_meta.name, output_meta.name, dtype


def load_image(
    path: Path,
    matrix: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str, str, dict[str, Any]]:
    try:
        with Image.open(path) as source:
            source_format = (source.format or "").upper()
            if source_format not in ("JPEG", "PNG"):
                raise ValueError(
                    f"只支持 JPEG/PNG 图像，实际格式为 {source_format or '未知'}"
                )
            image = ImageOps.exif_transpose(source)
            icc_profile = source.info.get("icc_profile")
            dpi = source.info.get("dpi")
            mode = image.mode
            bands = image.getbands()
            has_alpha = "A" in bands or "transparency" in image.info
            grayscale = mode in ("1", "L", "I", "F") or (
                mode == "LA"
            )

            if grayscale:
                if has_alpha:
                    gray_alpha = np.asarray(
                        image.convert("LA"),
                        dtype=np.float32,
                    ) / 255.0
                    y = np.ascontiguousarray(gray_alpha[..., 0])
                    alpha = np.ascontiguousarray(gray_alpha[..., 1])
                    output_mode = "LA"
                else:
                    y = np.asarray(
                        image.convert("L"),
                        dtype=np.float32,
                    ) / 255.0
                    alpha = None
                    output_mode = "L"
                uv = None
            elif has_alpha:
                rgba = np.asarray(
                    image.convert("RGBA"),
                    dtype=np.float32,
                ) / 255.0
                y, uv = rgb_to_yuv(
                    np.ascontiguousarray(rgba[..., :3]),
                    matrix,
                )
                alpha = np.ascontiguousarray(rgba[..., 3])
                output_mode = "RGBA"
            else:
                rgb_image = image if mode == "RGB" else image.convert("RGB")
                rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
                y, uv = rgb_to_yuv(
                    np.ascontiguousarray(rgb),
                    matrix,
                )
                alpha = None
                output_mode = "RGB"
    except OSError as exc:
        raise ValueError(f"无法读取图像：{path}") from exc

    metadata: dict[str, Any] = {}
    if icc_profile:
        metadata["icc_profile"] = icc_profile
    if isinstance(dpi, tuple) and len(dpi) == 2:
        metadata["dpi"] = dpi
    return y, uv, alpha, source_format, output_mode, metadata


def compose_image(
    upscaled_y: np.ndarray,
    uv: np.ndarray | None,
    alpha: np.ndarray | None,
    matrix: str,
    output_mode: str,
) -> Image.Image:
    y = np.asarray(upscaled_y, dtype=np.float32)
    if y.ndim != 2 or not np.isfinite(y).all():
        raise RuntimeError("ONNX 输出 luma 无效")
    np.clip(y, 0.0, 1.0, out=y)
    target_height, target_width = y.shape

    if output_mode in ("L", "LA"):
        pixels = np.empty(
            (*y.shape, 2 if output_mode == "LA" else 1),
            dtype=np.uint8,
        )
        np.rint(y * 255.0, out=pixels[..., 0], casting="unsafe")
        if output_mode == "LA":
            if alpha is None:
                raise RuntimeError("LA 输出缺少 alpha")
            upscaled_alpha = bilinear_resize(
                alpha,
                target_height,
                target_width,
            )
            np.clip(upscaled_alpha, 0.0, 1.0, out=upscaled_alpha)
            np.rint(
                upscaled_alpha * 255.0,
                out=pixels[..., 1],
                casting="unsafe",
            )
            mode = "LA"
        else:
            pixels = pixels[..., 0]
            mode = "L"
        return Image.fromarray(pixels, mode=mode)

    if uv is None:
        raise RuntimeError("RGB 输出缺少 UV")
    upscaled_uv = bilinear_resize(uv, target_height, target_width)
    rgb = yuv_to_rgb(y, upscaled_uv, matrix)
    np.clip(rgb, 0.0, 1.0, out=rgb)
    np.rint(rgb * 255.0, out=rgb)
    if output_mode == "RGBA":
        if alpha is None:
            raise RuntimeError("RGBA 输出缺少 alpha")
        upscaled_alpha = bilinear_resize(
            alpha,
            target_height,
            target_width,
        )
        np.clip(upscaled_alpha, 0.0, 1.0, out=upscaled_alpha)
        rgba = np.empty((*y.shape, 4), dtype=np.uint8)
        rgba[..., :3] = rgb.astype(np.uint8)
        rgba[..., 3] = np.rint(upscaled_alpha * 255.0).astype(np.uint8)
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


def resolve_output_format(
    requested: str,
    source_format: str,
) -> str:
    if requested == "original":
        return source_format
    return requested.upper()


def default_output_path(image_path: Path, output_format: str) -> Path:
    suffix = image_path.suffix.lower()
    valid_suffixes = OUTPUT_EXTENSIONS[output_format]
    if suffix not in valid_suffixes:
        suffix = valid_suffixes[0]
    return image_path.with_name(f"{image_path.stem}_x2{suffix}")


def resolve_output_path(
    requested: Path | None,
    image_path: Path,
    output_format: str,
) -> Path:
    if requested is None:
        return default_output_path(image_path, output_format)
    output = requested.expanduser()
    if not output.suffix:
        return output.with_suffix(OUTPUT_EXTENSIONS[output_format][0])
    if output.suffix.lower() not in OUTPUT_EXTENSIONS[output_format]:
        expected = "/".join(OUTPUT_EXTENSIONS[output_format])
        raise ValueError(
            f"--output 后缀必须为 {expected}，当前为 {output.suffix}"
        )
    return output


def batch_image_paths(
    root: Path,
    excluded_dir: Path | None = None,
) -> list[Path]:
    excluded = excluded_dir.resolve() if excluded_dir is not None else None
    paths = sorted(
        path
        for path in root.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and (
                excluded is None
                or not path.resolve().is_relative_to(excluded)
            )
        )
    )
    if not paths:
        raise ValueError(f"输入目录中没有 JPEG/PNG 图像：{root}")
    return paths


def resolve_batch_output_dir(
    input_dir: Path,
    requested: Path | None,
) -> Path:
    if requested is None:
        output_dir = input_dir.with_name(f"{input_dir.name}_x2")
    else:
        output_dir = requested.expanduser()
    output_dir = output_dir.resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"批量 --output 必须是目录：{output_dir}")
    return output_dir


def batch_output_path(
    output_dir: Path,
    input_dir: Path,
    image_path: Path,
    output_format: str,
) -> Path:
    relative = image_path.relative_to(input_dir)
    target_format = output_format.upper()
    suffix = image_path.suffix.lower()
    if target_format not in ("ORIGINAL", "JPEG", "PNG"):
        raise ValueError(f"不支持的输出格式：{output_format}")
    if target_format == "ORIGINAL":
        if suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的输入后缀：{image_path}")
    elif target_format == "JPEG":
        if suffix not in OUTPUT_EXTENSIONS["JPEG"]:
            suffix = OUTPUT_EXTENSIONS["JPEG"][0]
    else:
        suffix = OUTPUT_EXTENSIONS["PNG"][0]
    relative_output = relative.with_name(
        f"{relative.stem}_x2{suffix}"
    )
    return output_dir / relative_output


def write_image(
    image: Image.Image,
    path: Path,
    output_format: str,
    metadata: dict[str, Any],
    *,
    overwrite: bool,
    jpeg_quality: int,
    png_compress_level: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"拒绝覆盖已有图像：{path}")
    if output_format == "JPEG" and "A" in image.getbands():
        raise ValueError("JPEG 不支持 alpha；请输出 PNG")
    save_options: dict[str, Any] = {}
    if output_format == "JPEG":
        save_options.update(
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
        )
    else:
        save_options["compress_level"] = png_compress_level
    if metadata.get("icc_profile"):
        save_options["icc_profile"] = metadata["icc_profile"]
    if metadata.get("dpi"):
        save_options["dpi"] = metadata["dpi"]

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=path.suffix,
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        image.save(temporary, format=output_format, **save_options)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def infer_image(
    model_path: Path,
    image_path: Path,
    output_path: Path | None,
    *,
    output_format: str = "original",
    matrix: str = "bt709",
    provider: str = "auto",
    threads: int = 0,
    overwrite: bool = False,
    jpeg_quality: int = 100,
    png_compress_level: int = 5,
    session: ort.InferenceSession | None = None,
) -> dict[str, Any]:
    model_path = model_path.expanduser().resolve()
    image_path = image_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX 模型不存在：{model_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"输入图像不存在：{image_path}")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("--jpeg-quality 必须位于 1..100")
    if not 0 <= png_compress_level <= 9:
        raise ValueError("--png-compress-level 必须位于 0..9")

    y, uv, alpha, source_format, output_mode, metadata = load_image(
        image_path,
        matrix,
    )
    resolved_format = resolve_output_format(output_format, source_format)
    if resolved_format not in OUTPUT_EXTENSIONS:
        raise ValueError(f"不支持的输出格式：{resolved_format}")
    if resolved_format == "JPEG" and output_mode in ("LA", "RGBA"):
        raise ValueError("JPEG 不支持 alpha；请输出 PNG")
    destination = resolve_output_path(
        output_path,
        image_path,
        resolved_format,
    ).resolve()
    if destination == image_path:
        raise ValueError("输出路径不能覆盖输入图像")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"拒绝覆盖已有图像：{destination}")

    if session is None:
        session = create_session(model_path, provider, threads)
    input_name, output_name, dtype = validate_model_io(
        session,
        y.shape[0],
        y.shape[1],
    )
    model_input = np.ascontiguousarray(
        y[np.newaxis, np.newaxis, ...],
        dtype=dtype,
    )
    try:
        results = session.run([output_name], {input_name: model_input})
    except (InvalidArgument, RuntimeException) as exc:
        raise RuntimeError("ONNX 推理执行失败") from exc
    if len(results) != 1:
        raise RuntimeError("ONNX 返回了非预期的输出数量")
    upscaled = np.asarray(results[0])
    expected_shape = (
        1,
        1,
        y.shape[0] * 2,
        y.shape[1] * 2,
    )
    if upscaled.shape != expected_shape:
        raise RuntimeError(
            f"ONNX 输出形状不是 2×：预期 {expected_shape}，"
            f"实际 {upscaled.shape}"
        )
    if not np.isfinite(upscaled).all():
        raise RuntimeError("ONNX 输出包含 NaN 或 Inf")
    upscaled_y = np.asarray(upscaled[0, 0], dtype=np.float32)
    output_image = compose_image(
        upscaled_y,
        uv,
        alpha,
        matrix,
        output_mode,
    )
    write_image(
        output_image,
        destination,
        resolved_format,
        metadata,
        overwrite=overwrite,
        jpeg_quality=jpeg_quality,
        png_compress_level=png_compress_level,
    )
    return {
        "model": str(model_path),
        "input": str(image_path),
        "output": str(destination),
        "input_format": source_format,
        "output_format": resolved_format,
        "output_mode": output_image.mode,
        "input_shape": list(model_input.shape),
        "output_shape": list(upscaled.shape),
        "dtype": np.dtype(dtype).name,
        "matrix": matrix,
        "provider": session.get_providers()[0],
        "size_bytes": destination.stat().st_size,
    }


def infer_batch(
    model_path: Path,
    input_dir: Path,
    output_dir: Path | None,
    *,
    output_format: str = "original",
    matrix: str = "bt709",
    provider: str = "auto",
    threads: int = 0,
    overwrite: bool = False,
    jpeg_quality: int = 100,
    png_compress_level: int = 5,
) -> dict[str, Any]:
    model_path = model_path.expanduser().resolve()
    input_dir = input_dir.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX 模型不存在：{model_path}")
    if not input_dir.is_dir():
        raise ValueError(f"批量输入目录不存在：{input_dir}")
    destination_dir = resolve_batch_output_dir(input_dir, output_dir)
    if destination_dir == input_dir:
        raise ValueError("批量 --output 不能与输入目录相同")
    destination_dir.mkdir(parents=True, exist_ok=True)
    image_paths = batch_image_paths(input_dir, destination_dir)
    processed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    session: ort.InferenceSession | None = None

    for image_path in image_paths:
        destination = batch_output_path(
            destination_dir,
            input_dir,
            image_path,
            output_format,
        )
        if destination.exists() and not overwrite:
            skipped.append(
                {
                    "input": str(image_path.resolve()),
                    "output": str(destination.resolve()),
                    "reason": f"拒绝覆盖已有图像：{destination.resolve()}",
                }
            )
            continue
        try:
            if session is None:
                session = create_session(model_path, provider, threads)
            result = infer_image(
                model_path,
                image_path,
                destination,
                output_format=output_format,
                matrix=matrix,
                provider=provider,
                threads=threads,
                overwrite=overwrite,
                jpeg_quality=jpeg_quality,
                png_compress_level=png_compress_level,
                session=session,
            )
        except FileExistsError as exc:
            skipped.append(
                {
                    "input": str(image_path.resolve()),
                    "output": str(destination.resolve()),
                    "reason": str(exc),
                }
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            errors.append(
                {
                    "input": str(image_path.resolve()),
                    "output": str(destination.resolve()),
                    "error": str(exc),
                }
            )
        else:
            processed.append(result)

    return {
        "mode": "batch",
        "model": str(model_path),
        "input_directory": str(input_dir),
        "output_directory": str(destination_dir),
        "provider": session.get_providers()[0] if session is not None else None,
        "total": len(image_paths),
        "processed": len(processed),
        "skipped": len(skipped),
        "failed": len(errors),
        "results": processed,
        "skipped_results": skipped,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="NGU 2× luma ONNX 模型")
    parser.add_argument(
        "image",
        type=Path,
        help="JPEG/PNG 图像，或递归处理 JPEG/PNG 的输入目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="单图输出文件；批量时为输出目录",
    )
    parser.add_argument(
        "--output-format",
        choices=("original", "jpeg", "png"),
        default="original",
        help="输出格式；默认保持输入 JPEG/PNG 格式",
    )
    parser.add_argument(
        "--matrix",
        choices=tuple(LUMA_WEIGHTS),
        default="bt709",
        help="RGB/YUV 矩阵；默认使用项目训练的 BT.709",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "cpu", "cuda", "dml"),
        default="auto",
        help="ONNX Runtime provider；auto 按 CUDA、DML、CPU 顺序选择",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op 线程数；0 使用 ONNX Runtime 默认值",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=100,
        help="JPEG 输出质量，范围 1..100",
    )
    parser.add_argument(
        "--png-compress-level",
        type=int,
        default=5,
        help="PNG 压缩级别，范围 0..9",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖输出")
    args = parser.parse_args(argv)
    try:
        image = args.image.expanduser()
        common = {
            "output_format": args.output_format,
            "matrix": args.matrix,
            "provider": args.provider,
            "threads": args.threads,
            "overwrite": args.overwrite,
            "jpeg_quality": args.jpeg_quality,
            "png_compress_level": args.png_compress_level,
        }
        if image.is_dir():
            report = infer_batch(
                args.model,
                image,
                args.output,
                **common,
            )
        else:
            report = infer_image(
                args.model,
                image,
                args.output,
                **common,
            )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"推理失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report.get("failed", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
