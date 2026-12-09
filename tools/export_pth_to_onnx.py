#!/usr/bin/env python3
"""将 NGU 项目 PTH checkpoint 导出为动态或固定尺寸的 FP32/FP16 ONNX。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import onnx
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator
import torch

from ngu_pytorch.checkpoint import load_checkpoint


PRECISIONS = ("fp32", "fp16")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
ONNX_DTYPES = {"fp32": TensorProto.FLOAT, "fp16": TensorProto.FLOAT16}


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def resolve_sample_shape(
    fixed: bool,
    batch: int,
    height: int | None,
    width: int | None,
) -> tuple[int, int, int, int]:
    """解析动态 trace 或固定导出使用的输入形状。"""
    resolved_height = height if height is not None else (1080 if fixed else 11)
    resolved_width = width if width is not None else (1920 if fixed else 13)
    return batch, 1, resolved_height, resolved_width


def output_path(prefix: Path, precision: str, opset: int) -> Path:
    if prefix.suffix.lower() == ".onnx":
        prefix = prefix.with_suffix("")
    return prefix.with_name(f"{prefix.name}_{precision}_op{opset}.onnx")


def force_fixed_io_shapes(
    graph: onnx.ModelProto,
    sample_shape: tuple[int, int, int, int],
) -> None:
    """为固定导出显式写入输入与 2× 输出 shape 元数据。"""
    output_shape = (
        sample_shape[0],
        sample_shape[1],
        sample_shape[2] * 2,
        sample_shape[3] * 2,
    )
    for value_info, dimensions in (
        (graph.graph.input[0], sample_shape),
        (graph.graph.output[0], output_shape),
    ):
        shape = value_info.type.tensor_type.shape
        del shape.dim[:]
        for size in dimensions:
            shape.dim.add().dim_value = size


def validate_model(
    graph: onnx.ModelProto,
    precision: str,
    expected_opset: int,
    source: str,
    dynamic: bool,
    sample_shape: tuple[int, int, int, int],
) -> dict[str, object]:
    onnx.checker.check_model(graph)
    if not graph.graph.input or not graph.graph.output:
        raise ValueError(f"ONNX 计算图缺少输入或输出：{source}")
    tensor_input = graph.graph.input[0].type.tensor_type
    tensor_output = graph.graph.output[0].type.tensor_type
    actual_opset = graph.opset_import[0].version
    if actual_opset != expected_opset:
        raise ValueError(
            f"ONNX opset 不匹配：预期 {expected_opset}，实际 {actual_opset}：{source}"
        )
    if tensor_input.elem_type != ONNX_DTYPES[precision]:
        raise ValueError(f"ONNX 输入 dtype 不是 {precision}：{source}")
    if tensor_output.elem_type != ONNX_DTYPES[precision]:
        raise ValueError(f"ONNX 输出 dtype 不是 {precision}：{source}")
    input_dims = tensor_input.shape.dim
    output_dims = tensor_output.shape.dim
    expected = (0, 2, 3)
    expected_input_shape = list(sample_shape)
    expected_output_shape = [
        sample_shape[0],
        sample_shape[1],
        sample_shape[2] * 2,
        sample_shape[3] * 2,
    ]
    if dynamic:
        for index in expected:
            if not input_dims[index].dim_param:
                raise ValueError(f"ONNX 输入轴 {index} 不是动态轴：{source}")
            if not output_dims[index].dim_param:
                raise ValueError(f"ONNX 输出轴 {index} 不是动态轴：{source}")
        input_dynamic_axes = [
            input_dims[index].dim_param for index in expected
        ]
        output_dynamic_axes = [
            output_dims[index].dim_param for index in expected
        ]
        input_shape = [
            input_dynamic_axes[0],
            1,
            input_dynamic_axes[1],
            input_dynamic_axes[2],
        ]
        output_shape = [
            output_dynamic_axes[0],
            1,
            output_dynamic_axes[1],
            output_dynamic_axes[2],
        ]
    else:
        actual_input_shape = [dimension.dim_value for dimension in input_dims]
        actual_output_shape = [dimension.dim_value for dimension in output_dims]
        if actual_input_shape != expected_input_shape:
            raise ValueError(
                f"ONNX 固定输入形状不匹配：预期 {expected_input_shape}，"
                f"实际 {actual_input_shape}：{source}"
            )
        if actual_output_shape != expected_output_shape:
            raise ValueError(
                f"ONNX 固定输出形状不匹配：预期 {expected_output_shape}，"
                f"实际 {actual_output_shape}：{source}"
            )
        input_shape = actual_input_shape
        output_shape = actual_output_shape
        input_dynamic_axes = []
        output_dynamic_axes = []
    return {
        "opset": actual_opset,
        "precision": precision,
        "size_mode": "dynamic" if dynamic else "fixed",
        "input_shape": input_shape,
        "output_shape": output_shape,
        "input_dynamic_axes": input_dynamic_axes,
        "output_dynamic_axes": output_dynamic_axes,
        "node_count": len(graph.graph.node),
    }


def validate_export(
    path: Path,
    precision: str,
    expected_opset: int,
    dynamic: bool,
    sample_shape: tuple[int, int, int, int],
) -> dict[str, object]:
    graph = onnx.load(path)
    return {
        "path": str(path),
        **validate_model(
            graph,
            precision,
            expected_opset,
            str(path),
            dynamic,
            sample_shape,
        ),
    }


def simplify_export(
    raw_path: Path,
    output: Path,
    precision: str,
    opset: int,
    sample_shape: tuple[int, int, int, int],
    dynamic: bool,
) -> dict[str, object]:
    """使用 onnxsim 简化并验证动态或固定 ONNX 图。"""
    from onnxsim import simplify

    original = onnx.load(raw_path)
    if not dynamic:
        force_fixed_io_shapes(original, sample_shape)
    original_nodes = len(original.graph.node)
    simplified, simplify_ok = simplify(
        original,
        check_n=0,
        test_input_shapes={"luma": list(sample_shape)},
    )
    if not simplify_ok:
        raise RuntimeError(f"onnxsim 简化失败：{raw_path}")
    if not dynamic:
        force_fixed_io_shapes(simplified, sample_shape)
    report = validate_model(
        simplified,
        precision,
        opset,
        str(output),
        dynamic,
        sample_shape,
    )
    simplified_nodes = int(report["node_count"])
    numpy_dtype = np.float16 if precision == "fp16" else np.float32
    value_count = int(np.prod(sample_shape))
    sample_input = np.linspace(
        -0.25,
        1.25,
        num=value_count,
        dtype=numpy_dtype,
    ).reshape(sample_shape)
    original_output = ReferenceEvaluator(original).run(None, {"luma": sample_input})[0]
    simplified_output = ReferenceEvaluator(simplified).run(
        None,
        {"luma": sample_input},
    )[0]
    tolerance = (3e-3, 3e-3) if precision == "fp16" else (2e-5, 2e-5)
    difference = float(np.max(np.abs(simplified_output - original_output)))
    if (
        simplified_output.dtype != numpy_dtype
        or not np.isfinite(simplified_output).all()
        or not np.allclose(
            simplified_output,
            original_output,
            rtol=tolerance[0],
            atol=tolerance[1],
        )
    ):
        raise RuntimeError(
            f"onnxsim 简化后语义不一致：{output}，最大绝对误差 {difference}"
        )
    onnx.save_model(simplified, output)
    saved = validate_export(
        output,
        precision,
        opset,
        dynamic,
        sample_shape,
    )
    saved["simplified"] = True
    saved["nodes_before_sim"] = original_nodes
    saved["nodes_after_sim"] = simplified_nodes
    saved["removed_nodes"] = original_nodes - simplified_nodes
    saved["sim_check_shape"] = list(sample_shape)
    saved["sim_check_max_abs"] = difference
    return saved


def export_one(
    checkpoint: Path,
    output: Path,
    precision: str,
    *,
    batch: int,
    height: int,
    width: int,
    opset: int,
    simplify: bool,
    fixed: bool,
) -> dict[str, object]:
    if batch <= 0 or height <= 0 or width <= 0:
        raise ValueError("dummy input 的 batch/height/width 必须为正数")
    model = load_checkpoint(checkpoint).cpu().eval()
    dtype = DTYPES[precision]
    model = model.to(dtype=dtype)
    sample = torch.zeros((batch, 1, height, width), dtype=dtype)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有 ONNX 文件：{output}")
    export_target = output
    raw_path: Path | None = None
    if simplify:
        raw_path = output.with_name(
            f".{output.name}.{uuid.uuid4().hex}.raw.onnx"
        )
        export_target = raw_path
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (sample,),
                str(export_target),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=("luma",),
                output_names=("upscaled_luma",),
                dynamic_axes=None
                if fixed
                else {
                    "luma": {0: "batch", 2: "height", 3: "width"},
                    "upscaled_luma": {
                        0: "batch",
                        2: "output_height",
                        3: "output_width",
                    },
                },
                dynamo=False,
            )
        if fixed:
            fixed_graph = onnx.load(export_target)
            force_fixed_io_shapes(fixed_graph, tuple(sample.shape))
            onnx.save_model(fixed_graph, export_target)
        if simplify and raw_path is not None:
            return simplify_export(
                raw_path,
                output,
                precision,
                opset,
                tuple(sample.shape),
                dynamic=not fixed,
            )
        report = validate_export(
            output,
            precision,
            opset,
            dynamic=not fixed,
            sample_shape=tuple(sample.shape),
        )
        report["simplified"] = False
        return report
    finally:
        if raw_path is not None and raw_path.exists():
            raw_path.unlink()


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="项目 PTH checkpoint 路径")
    parser.add_argument(
        "--output",
        type=Path,
        help="ONNX 输出前缀；省略时沿用输入 PTH 的文件名与目录",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "both"),
        default="both",
        help="导出精度；both 同时生成 FP32 和 PyTorch 原生 FP16",
    )
    parser.add_argument(
        "--fixed",
        "--fixed-size",
        action="store_true",
        dest="fixed",
        help="导出固定 batch/H/W；H/W 未指定时使用 FHD 1080x1920",
    )
    parser.add_argument("--batch", type=int, default=1, help="导出使用的 batch")
    parser.add_argument(
        "--height",
        type=int,
        help="输入高度；动态图 trace 默认 11，固定图默认 1080",
    )
    parser.add_argument(
        "--width",
        type=int,
        help="输入宽度；动态图 trace 默认 13，固定图默认 1920",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset 版本，默认 18")
    parser.add_argument(
        "--sim",
        action="store_true",
        help="使用 onnxsim 简化 ONNX，并重新校验 dtype、opset 与输入尺寸模式",
    )
    args = parser.parse_args(argv)
    _, _, args.height, args.width = resolve_sample_shape(
        args.fixed,
        args.batch,
        args.height,
        args.width,
    )
    selected = PRECISIONS if args.precision == "both" else (args.precision,)
    output_prefix = args.output if args.output is not None else args.checkpoint.with_suffix("")
    reports = []
    try:
        for precision in selected:
            target = output_path(output_prefix, precision, args.opset)
            reports.append(
                export_one(
                    args.checkpoint,
                    target,
                    precision,
                    batch=args.batch,
                    height=args.height,
                    width=args.width,
                    opset=args.opset,
                    simplify=args.sim,
                    fixed=args.fixed,
                )
            )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps({"models": reports}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
