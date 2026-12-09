from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from ngu_pytorch.checkpoint import (
    checkpoint_filename,
    load_checkpoint,
    save_checkpoint,
)
from ngu_pytorch.model import NGU2x


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "fp32"
EXPORT_TOOL = runpy.run_path(ROOT / "tools" / "export_pth_to_onnx.py")


pytestmark = pytest.mark.skipif(
    not (WEIGHTS / "manifest.json").is_file(),
    reason="私有 FP32 权重档尚未提取",
)


@pytest.mark.parametrize(
    "mode,option,include_option,expected",
    [
        ("aa", 0, False, "NGU_ce_AA_vhigh_x2.pth"),
        ("sharp", 0, False, "NGU_ce_Sharp_vhigh_x2.pth"),
        ("sharp", 0, True, "NGU_ce_Sharp_opt0_vhigh_x2.pth"),
        ("sharp", 5, None, "NGU_ce_Sharp_opt5_vhigh_x2.pth"),
        ("sharp", 14, None, "NGU_ce_Sharp_opt14_vhigh_x2.pth"),
        ("soft", 0, False, "NGU_ce_Soft_vhigh_x2.pth"),
        ("standard", 0, False, "NGU_ce_Std_vhigh_x2.pth"),
    ],
)
def test_checkpoint_filename(
    mode: str,
    option: int,
    include_option: bool | None,
    expected: str,
) -> None:
    assert (
        checkpoint_filename(
            mode,
            "very_high",
            option,
            include_option=include_option,
        )
        == expected
    )


@pytest.mark.parametrize(
    "option_args,expected",
    [
        ([], "NGU_ce_Sharp_vhigh_x2.pth"),
        (["--option", "0"], "NGU_ce_Sharp_opt0_vhigh_x2.pth"),
    ],
)
def test_cli_uses_standard_default_checkpoint_name(
    tmp_path: Path,
    option_args: list[str],
    expected: str,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ngu_pytorch.cli",
            "checkpoint",
            "--weights-root",
            str(WEIGHTS),
            "--mode",
            "sharp",
            "--quality",
            "very_high",
            *option_args,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "outputs" / expected).is_file()


def _source(height: int = 5, width: int = 7) -> torch.Tensor:
    y = torch.arange(height, dtype=torch.float32).reshape(1, 1, height, 1)
    x = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
    return ((x * 0.13 + y * 0.07) % 1.7) - 0.35


def test_fixed_export_defaults_to_fhd() -> None:
    resolve_sample_shape = EXPORT_TOOL["resolve_sample_shape"]
    assert resolve_sample_shape(True, 1, None, None) == (1, 1, 1080, 1920)
    assert resolve_sample_shape(False, 1, None, None) == (1, 1, 11, 13)
    assert resolve_sample_shape(True, 2, 720, 1280) == (2, 1, 720, 1280)


@pytest.mark.parametrize("mode,option", [("aa", 0), ("sharp", 14)])
def test_checkpoint_round_trip(
    tmp_path: Path,
    mode: str,
    option: int,
) -> None:
    model = NGU2x.from_weights(
        WEIGHTS,
        mode=mode,
        quality="very_high",
        option=option,
    ).eval()
    checkpoint = save_checkpoint(model, tmp_path / f"{mode}.pth")
    restored = load_checkpoint(checkpoint)
    source = _source()
    with torch.no_grad():
        expected = model.strict_forward(source)
        actual = restored.strict_forward(source)
    assert torch.equal(
        expected.contiguous().view(torch.uint32),
        actual.contiguous().view(torch.uint32),
    )


@pytest.mark.parametrize("mode,option", [("aa", 0), ("sharp", 14)])
def test_pth_to_onnx_exports_dynamic_fp32_and_native_fp16(
    tmp_path: Path,
    mode: str,
    option: int,
) -> None:
    model = NGU2x.from_weights(
        WEIGHTS,
        mode=mode,
        quality="very_high",
        option=option,
    ).eval()
    checkpoint_name = checkpoint_filename(mode, "very_high", option)
    checkpoint = save_checkpoint(model, tmp_path / checkpoint_name)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "export_pth_to_onnx.py"),
            str(checkpoint),
            "--precision",
            "both",
            "--height",
            "5",
            "--width",
            "7",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert {entry["precision"] for entry in report["models"]} == {"fp32", "fp16"}
    assert all(entry["size_mode"] == "dynamic" for entry in report["models"])
    assert all(
        entry["input_dynamic_axes"] == ["batch", "height", "width"]
        for entry in report["models"]
    )
    assert all(
        entry["output_dynamic_axes"]
        == ["batch", "output_height", "output_width"]
        for entry in report["models"]
    )
    assert all(entry["opset"] == 18 for entry in report["models"])
    output_prefix = Path(checkpoint_name).stem
    assert (tmp_path / f"{output_prefix}_fp32_op18.onnx").is_file()
    assert (tmp_path / f"{output_prefix}_fp16_op18.onnx").is_file()
    for precision, dtype in (("fp32", np.float32), ("fp16", np.float16)):
        evaluator = ReferenceEvaluator(
            str(tmp_path / f"{output_prefix}_{precision}_op18.onnx")
        )
        for height, width in ((3, 4), (5, 7)):
            result = evaluator.run(
                None,
                {"luma": np.zeros((2, 1, height, width), dtype=dtype)},
            )[0]
            assert result.shape == (2, 1, height * 2, width * 2)
            assert result.dtype == dtype


@pytest.mark.parametrize("mode,option", [("aa", 0), ("sharp", 14)])
def test_pth_to_onnx_sim_reduces_graph_and_preserves_dynamics(
    tmp_path: Path,
    mode: str,
    option: int,
) -> None:
    model = NGU2x.from_weights(
        WEIGHTS,
        mode=mode,
        quality="very_high",
        option=option,
    ).eval()
    checkpoint_name = checkpoint_filename(mode, "very_high", option)
    checkpoint = save_checkpoint(model, tmp_path / checkpoint_name)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "export_pth_to_onnx.py"),
            str(checkpoint),
            "--precision",
            "fp16",
            "--height",
            "5",
            "--width",
            "7",
            "--sim",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    entry = json.loads(result.stdout)["models"][0]
    assert entry["simplified"] is True
    assert entry["nodes_before_sim"] > entry["nodes_after_sim"] > 0
    assert entry["removed_nodes"] == (
        entry["nodes_before_sim"] - entry["nodes_after_sim"]
    )
    assert entry["opset"] == 18
    assert entry["input_dynamic_axes"] == ["batch", "height", "width"]
    assert entry["sim_check_shape"] == [1, 1, 5, 7]
    assert entry["sim_check_max_abs"] <= 3e-3
    output = tmp_path / f"{Path(checkpoint_name).stem}_fp16_op18.onnx"
    graph = onnx.load(output)
    assert len(graph.graph.node) == entry["nodes_after_sim"]
    if not model.is_aa:
        operators = [node.op_type for node in graph.graph.node]
        assert operators.count("Conv") == 8
        assert operators.count("ConvTranspose") == 3
        assert operators.count("LeakyRelu") == 8
        assert "Einsum" not in operators
        assert len(operators) <= 48
    else:
        operators = [node.op_type for node in graph.graph.node]
        assert operators.count("Conv") == 9
        assert "DepthToSpace" in operators
        assert len(operators) <= 52
    evaluator = ReferenceEvaluator(str(output))
    for height, width in ((3, 4), (5, 7)):
        source = np.linspace(
            -0.2,
            1.2,
            num=height * width,
            dtype=np.float16,
        ).reshape(1, 1, height, width)
        actual = evaluator.run(None, {"luma": source})[0]
        assert actual.shape == (1, 1, height * 2, width * 2)
        assert actual.dtype == np.float16


@pytest.mark.parametrize(
    "fixed_flag,use_sim",
    [("--fixed", False), ("--fixed-size", True)],
)
def test_pth_to_onnx_fixed_shape_export(
    tmp_path: Path,
    fixed_flag: str,
    use_sim: bool,
) -> None:
    checkpoint_name = checkpoint_filename("sharp", "very_high", 0)
    model = NGU2x.from_weights(
        WEIGHTS,
        mode="sharp",
        quality="very_high",
        option=0,
    ).eval()
    checkpoint = save_checkpoint(model, tmp_path / checkpoint_name)
    command = [
        sys.executable,
        str(ROOT / "tools" / "export_pth_to_onnx.py"),
        str(checkpoint),
        "--precision",
        "fp16",
        fixed_flag,
        "--height",
        "5",
        "--width",
        "7",
    ]
    if use_sim:
        command.append("--sim")
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    entry = json.loads(result.stdout)["models"][0]
    assert entry["size_mode"] == "fixed"
    assert entry["input_shape"] == [1, 1, 5, 7]
    assert entry["output_shape"] == [1, 1, 10, 14]
    assert entry["input_dynamic_axes"] == []
    assert entry["output_dynamic_axes"] == []
    output = tmp_path / f"{Path(checkpoint_name).stem}_fp16_op18.onnx"
    graph = onnx.load(output)
    assert [
        dimension.dim_value
        for dimension in graph.graph.input[0].type.tensor_type.shape.dim
    ] == [1, 1, 5, 7]
    assert [
        dimension.dim_value
        for dimension in graph.graph.output[0].type.tensor_type.shape.dim
    ] == [1, 1, 10, 14]
    evaluator = ReferenceEvaluator(str(output))
    actual = evaluator.run(
        None,
        {
            "luma": np.zeros(
                (1, 1, 5, 7),
                dtype=np.float16,
            )
        },
    )[0]
    assert actual.shape == (1, 1, 10, 14)
