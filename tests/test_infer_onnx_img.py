from __future__ import annotations

import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
import pytest


pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
INFER = runpy.run_path(ROOT / "tools" / "infer_onnx_img.py")


def save_resize_model(path: Path, precision: str = "fp32") -> Path:
    elem_type = (
        TensorProto.FLOAT
        if precision == "fp32"
        else TensorProto.FLOAT16
    )
    input_info = helper.make_tensor_value_info(
        "luma",
        elem_type,
        ("batch", 1, "height", "width"),
    )
    output_info = helper.make_tensor_value_info(
        "upscaled_luma",
        elem_type,
        ("batch", 1, "output_height", "output_width"),
    )
    resize = helper.make_node(
        "Resize",
        ("luma", "", "scales"),
        ("upscaled_luma",),
        mode="linear",
        coordinate_transformation_mode="half_pixel",
        name="bilinear_2x",
    )
    scales = numpy_helper.from_array(
        np.array((1.0, 1.0, 2.0, 2.0), dtype=np.float32),
        name="scales",
    )
    graph = helper.make_graph(
        (resize,),
        "bilinear_2x",
        (input_info,),
        (output_info,),
        initializer=(scales,),
    )
    model = helper.make_model(
        graph,
        opset_imports=(helper.make_opsetid("", 18),),
        producer_name="ngu-pytorch-test",
    )
    onnx.checker.check_model(model)
    onnx.save_model(model, path)
    return path


def test_bilinear_resize_matches_pillow_half_pixel_sampling() -> None:
    source = np.array(
        (
            (
                (0.0, 0.1, 0.2),
                (0.2, 0.3, 0.4),
                (0.4, 0.5, 0.6),
            ),
            (
                (0.6, 0.7, 0.8),
                (0.8, 0.9, 1.0),
                (1.0, 0.0, 0.5),
            ),
        ),
        dtype=np.float32,
    )
    quantized = np.rint(source * 255.0).astype(np.float32) / 255.0
    actual = INFER["bilinear_resize"](quantized, 4, 6)
    expected = np.asarray(
        Image.fromarray(
            np.rint(source * 255.0).astype(np.uint8),
        ).resize((6, 4), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    np.testing.assert_allclose(actual[..., :2], expected[..., :2], atol=1 / 255)
    np.testing.assert_allclose(
        actual[..., 0],
        np.asarray(
            Image.fromarray(
                np.rint(source[..., 0] * 255.0).astype(np.uint8),
            ).resize((6, 4), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0,
        atol=1 / 255,
    )


def test_png_inference_preserves_format_and_uses_bilinear_alpha(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = save_resize_model(tmp_path / "resize.onnx")
    source_rgba = np.array(
        (
            ((255, 0, 0, 0), (0, 255, 0, 128), (0, 0, 255, 255)),
            ((255, 255, 0, 64), (0, 255, 255, 192), (255, 0, 255, 255)),
        ),
        dtype=np.uint8,
    )
    image_path = tmp_path / "source.png"
    Image.fromarray(source_rgba, mode="RGBA").save(image_path)

    assert INFER["main"](
        [
            str(model),
            str(image_path),
            "--provider",
            "cpu",
        ]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    output = Path(report["output"])
    assert output == tmp_path / "source_x2.png"
    assert report["output_format"] == "PNG"
    assert report["output_mode"] == "RGBA"
    assert report["input_shape"] == [1, 1, 2, 3]
    assert report["output_shape"] == [1, 1, 4, 6]

    with Image.open(output) as result:
        actual = np.asarray(result).copy()
        assert result.format == "PNG"
        assert result.size == (6, 4)
        assert result.mode == "RGBA"
    expected_rgb = np.asarray(
        Image.fromarray(source_rgba, mode="RGBA").convert("RGB").resize(
            (6, 4),
            Image.Resampling.BILINEAR,
        )
    )
    expected_alpha = np.asarray(
        Image.fromarray(source_rgba[..., 3], mode="L").resize(
            (6, 4),
            Image.Resampling.BILINEAR,
        )
    )
    np.testing.assert_allclose(
        actual[..., :3].astype(np.int16),
        expected_rgb.astype(np.int16),
        atol=2,
    )
    np.testing.assert_allclose(
        actual[..., 3].astype(np.int16),
        expected_alpha.astype(np.int16),
        atol=1,
    )


def test_jpeg_output_defaults_to_original_format_and_protects_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = save_resize_model(tmp_path / "resize.onnx")
    image_path = tmp_path / "photo.jpeg"
    Image.new("RGB", (3, 2), (45, 126, 203)).save(
        image_path,
        quality=94,
        subsampling=0,
    )

    assert INFER["main"](
        [
            str(model),
            str(image_path),
            "--provider",
            "cpu",
            "--jpeg-quality",
            "91",
        ]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    output = Path(report["output"])
    assert output == tmp_path / "photo_x2.jpeg"
    with Image.open(output) as result:
        assert result.format == "JPEG"
        assert result.size == (6, 4)
    first = output.read_bytes()

    assert INFER["main"](
        [
            str(model),
            str(image_path),
            "--provider",
            "cpu",
        ]
    ) == 1
    assert output.read_bytes() == first
    assert "拒绝覆盖已有图像" in capsys.readouterr().err


@pytest.mark.parametrize("precision", ("fp32", "fp16"))
def test_model_dtype_is_selected_from_onnx_metadata(
    tmp_path: Path,
    precision: str,
) -> None:
    model = save_resize_model(tmp_path / f"resize-{precision}.onnx", precision)
    session = INFER["create_session"](model, "cpu", 0)
    _, _, dtype = INFER["validate_model_io"](session, 3, 5)
    expected = np.float32 if precision == "fp32" else np.float16
    assert dtype == np.dtype(expected)


def test_fixed_shape_mismatch_is_reported_before_session_run(
    tmp_path: Path,
) -> None:
    model_path = save_resize_model(tmp_path / "resize.onnx")
    model = onnx.load(model_path)
    shape = model.graph.input[0].type.tensor_type.shape
    shape.dim[2].ClearField("dim_param")
    shape.dim[2].dim_value = 2
    shape.dim[3].ClearField("dim_param")
    shape.dim[3].dim_value = 3
    onnx.save_model(model, model_path)
    session = INFER["create_session"](model_path, "cpu", 0)

    with pytest.raises(ValueError, match="固定输入尺寸不匹配"):
        INFER["validate_model_io"](session, 4, 3)


def test_provider_supports_dml_and_auto_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        INFER["ort"],
        "get_available_providers",
        lambda: [
            "CPUExecutionProvider",
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
        ],
    )
    assert INFER["resolve_providers"]("dml") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert INFER["resolve_providers"]("auto") == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setattr(
        INFER["ort"],
        "get_available_providers",
        lambda: ["CPUExecutionProvider", "DmlExecutionProvider"],
    )
    assert INFER["resolve_providers"]("auto") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_cli_defaults_to_jpeg_100_and_png_5(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.onnx"
    image = tmp_path / "input.png"
    model.touch()
    image.touch()
    captured: dict[str, Any] = {}

    def fake_infer_image(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"failed": 0}

    monkeypatch.setitem(
        INFER["main"].__globals__,
        "infer_image",
        fake_infer_image,
    )
    assert INFER["main"]([str(model), str(image), "--provider", "cpu"]) == 0
    json.loads(capsys.readouterr().out)
    assert captured["jpeg_quality"] == 100
    assert captured["png_compress_level"] == 5


def test_batch_directory_preserves_relative_paths_and_skips_existing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = save_resize_model(tmp_path / "resize.onnx")
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    (input_dir / "nested").mkdir(parents=True)
    Image.new("RGB", (3, 2), (10, 20, 30)).save(
        input_dir / "plain.png"
    )
    Image.new("RGB", (4, 3), (40, 50, 60)).save(
        input_dir / "nested" / "photo.jpg",
        quality=100,
        subsampling=0,
    )

    arguments = [
        str(model),
        str(input_dir),
        "--output",
        str(output_dir),
        "--provider",
        "cpu",
    ]
    assert INFER["main"](arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["mode"] == "batch"
    assert first["total"] == 2
    assert first["processed"] == 2
    assert first["skipped"] == 0
    assert first["failed"] == 0
    assert (output_dir / "plain_x2.png").is_file()
    assert (output_dir / "nested" / "photo_x2.jpg").is_file()

    assert INFER["main"](arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["processed"] == 0
    assert second["skipped"] == 2
    assert second["failed"] == 0

    assert INFER["main"]([*arguments, "--overwrite"]) == 0
    third = json.loads(capsys.readouterr().out)
    assert third["processed"] == 2
    assert third["skipped"] == 0


def test_batch_reports_file_errors_without_hiding_other_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = save_resize_model(tmp_path / "resize.onnx")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    Image.new("RGB", (2, 2), (80, 90, 100)).save(
        input_dir / "valid.png"
    )
    (input_dir / "broken.png").write_bytes(b"not-a-png")

    assert INFER["main"](
        [
            str(model),
            str(input_dir),
            "--provider",
            "cpu",
        ]
    ) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["total"] == 2
    assert report["processed"] == 1
    assert report["skipped"] == 0
    assert report["failed"] == 1
    assert report["errors"][0]["input"].endswith("broken.png")


def test_batch_output_inside_input_is_not_reprocessed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = save_resize_model(tmp_path / "resize.onnx")
    input_dir = tmp_path / "input"
    output_dir = input_dir / "generated"
    input_dir.mkdir()
    Image.new("RGB", (3, 2), (110, 120, 130)).save(
        input_dir / "source.png"
    )

    arguments = [
        str(model),
        str(input_dir),
        "--output",
        str(output_dir),
        "--provider",
        "cpu",
    ]
    assert INFER["main"](arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["total"] == 1
    assert INFER["main"](arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["total"] == 1
    assert second["skipped"] == 1
