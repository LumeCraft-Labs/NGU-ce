from __future__ import annotations

import json
from pathlib import Path
import re
import runpy

import pytest
import torch

from ngu_pytorch.catalog import select_model
from ngu_pytorch.checkpoint import save_checkpoint
from ngu_pytorch.model import NGU2x
from ngu_pytorch.weights import LayerParameters, LoadedModel


ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(ROOT / "tools" / "export_pth_to_mpv.py")


def synthetic_model(mode: str, quality: str, option: int = 0) -> NGU2x:
    spec = select_model(mode, quality, option)
    layers: list[LayerParameters] = []
    for index, stage in enumerate(spec.stages):
        count = (
            stage.out_channels
            * stage.in_channels
            * stage.kernel_size
            * stage.kernel_size
        )
        weight = (
            torch.arange(count, dtype=torch.float32).reshape(
                stage.out_channels,
                stage.in_channels,
                stage.kernel_size,
                stage.kernel_size,
            )
            / max(count, 1)
            / 32.0
            + 0.01
            + index * 0.001
        )
        bias = torch.arange(
            stage.out_channels,
            dtype=torch.float32,
        ) / 2550.0
        layers.append(
            LayerParameters(
                index=stage.index,
                in_channels=stage.in_channels,
                out_channels=stage.out_channels,
                kernel_size=stage.kernel_size,
                weight=weight,
                bias=bias,
            )
        )
    head_count = 3 if spec.is_aa else 1
    return NGU2x(
        LoadedModel(
            spec,
            tuple(layers[:-head_count]),
            tuple(layers[-head_count:]),
        )
    ).eval()


def save_synthetic(
    tmp_path: Path,
    mode: str,
    quality: str,
    option: int = 0,
) -> tuple[Path, NGU2x]:
    model = synthetic_model(mode, quality, option)
    checkpoint = save_checkpoint(model, tmp_path / f"{mode}-{quality}-{option}.pth")
    return checkpoint, model


def test_pth_loader_preserves_fp32_and_quantizes_fp16(tmp_path: Path) -> None:
    checkpoint, model = save_synthetic(tmp_path, "sharp", "very_high")

    _, fp32_layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    _, fp16_layers = EXPORT["load_pth_layers"](checkpoint, "fp16")

    expected_fp32 = tuple(
        model.body[0].weight.contiguous().reshape(-1).tolist()
    )
    expected_fp16 = tuple(
        model.body[0].weight.to(torch.float16)
        .to(torch.float32)
        .contiguous()
        .reshape(-1)
        .tolist()
    )
    assert fp32_layers[0][0:2] == (1, 16)
    assert fp32_layers[0][2] == expected_fp32
    assert fp16_layers[0][2] == expected_fp16
    assert fp16_layers[-1][2] == tuple(
        model.head_weight.to(torch.float16)
        .to(torch.float32)
        .contiguous()
        .reshape(-1)
        .tolist()
    )


def test_pth_loader_reconstructs_original_aa_heads(tmp_path: Path) -> None:
    checkpoint, model = save_synthetic(tmp_path, "aa", "low")

    _, layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    heads = layers[-3:]

    for lane, (weight_lane, bias_lane) in enumerate(((1, 0), (0, 1), (2, 2))):
        assert heads[lane][2] == tuple(
            model.head.weight[weight_lane]
            .contiguous()
            .reshape(-1)
            .tolist()
        )
        assert heads[lane][3] == (model.head.bias[bias_lane].item(),)


@pytest.mark.parametrize(
    ("quality", "mode", "expected_passes"),
    (
        ("low", "sharp", 1),
        ("medium", "sharp", 2),
        ("high", "sharp", 4),
        ("very_high", "sharp", 5),
        ("very_high", "aa", 5),
    ),
)
@pytest.mark.parametrize("native_fp16", (False, True))
def test_pth_render_schedule_matches_libplacebo_contract(
    tmp_path: Path,
    quality: str,
    mode: str,
    expected_passes: int,
    native_fp16: bool,
) -> None:
    checkpoint, _ = save_synthetic(tmp_path, mode, quality)
    model, layers = EXPORT["load_pth_layers"](checkpoint, "fp32")

    glsl = EXPORT["render"](
        model.model_id,
        layers,
        model.is_aa,
        native_fp16,
        "TestShader",
    )

    assert "\r" not in glsl
    assert glsl.startswith(
        "// 文档 https://github.com/hooke007/mpv_PlayKit/wiki/4_GLSL"
        "\n\n\n//!HOOK LUMA"
    )
    assert glsl.endswith("\n\n")
    assert glsl.count("//!HOOK LUMA") == expected_passes
    assert glsl.count("//!COMPUTE ") == expected_passes
    assert glsl.count(f"//!WHEN {EXPORT['WHEN']}") == expected_passes
    assert glsl.count("#endif\n\n") == expected_passes
    assert ("#define NGU_NATIVE_FP16 1" in glsl) is native_fp16
    assert ("//!OFFSET -0.5 -0.5" in glsl) is model.is_aa

    rank = {
        "HOOK": 0,
        "BIND": 1,
        "SAVE": 2,
        "DESC": 3,
        "OFFSET": 4,
        "WIDTH": 5,
        "HEIGHT": 6,
        "WHEN": 7,
        "COMPONENTS": 8,
        "COMPUTE": 9,
    }
    blocks = [
        block
        for block in re.split(r"(?=//!HOOK LUMA)", glsl)
        if block.startswith("//!HOOK LUMA")
    ]
    for block in blocks:
        header = block.split("\n\n", 1)[0]
        directives = re.findall(r"^//!([A-Z]+)", header, re.MULTILINE)
        assert directives == sorted(directives, key=rank.get)


def test_export_cli_writes_private_shader_and_protects_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint, _ = save_synthetic(tmp_path, "sharp", "low")
    output = tmp_path / "mpv-shader" / "student.glsl"

    assert EXPORT["main"](
        [
            str(checkpoint),
            "--output",
            str(output),
            "--shader-name",
            "StudentTest",
            "--precision",
            "fp16",
        ]
    ) == 0
    first = output.read_bytes()
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == str(output.resolve())
    assert report["precision"] == "fp16"
    assert report["pass_count"] == 1
    assert report["model"]["id"] == "sharp_2x_low"
    assert first.startswith(
        "// 文档 https://github.com/hooke007/mpv_PlayKit/wiki/4_GLSL\n"
        .encode()
    )

    assert EXPORT["main"](
        [
            str(checkpoint),
            "--output",
            str(output),
        ]
    ) == 1
    assert output.read_bytes() == first

    assert EXPORT["main"](
        [
            str(checkpoint),
            "--output",
            str(output),
            "--shader-name",
            "StudentTest",
            "--overwrite",
        ]
    ) == 0
