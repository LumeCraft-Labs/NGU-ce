from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import runpy
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from ngu_pytorch.catalog import load_catalog, select_model
from ngu_pytorch.checkpoint import save_checkpoint
from ngu_pytorch.model import NGU2x
from ngu_pytorch.ops import transposed_residual
from ngu_pytorch.weights import LayerParameters, LoadedModel

if TYPE_CHECKING:
    from ngu_pytorch.catalog import ModelSpec


ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(ROOT / "tools" / "export_pth_to_magpie.py")

D3D_PRELUDE = r"""
#define MF @MAGPIE_FLOAT@
#define MF1 @MAGPIE_FLOAT@1
#define MF2 @MAGPIE_FLOAT@2
#define MF3 @MAGPIE_FLOAT@3
#define MF4 @MAGPIE_FLOAT@4
uint2 Rmp8x8(uint id) { return uint2(id / 8, id % 8); }
uint2 GetInputSize() { return uint2(640, 360); }
float2 GetInputPt() { return float2(1.0 / 640.0, 1.0 / 360.0); }
uint2 GetOutputSize() { return uint2(1280, 720); }
float2 GetOutputPt() { return float2(1.0 / 1280.0, 1.0 / 720.0); }
"""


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
        bias = torch.arange(stage.out_channels, dtype=torch.float32) / 2550.0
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
) -> Path:
    model = synthetic_model(mode, quality, option)
    return save_checkpoint(model, tmp_path / f"{mode}-{quality}-{option}.pth")


def catalog_layers(spec: ModelSpec) -> list[tuple]:
    head_count = 3 if spec.is_aa else 1
    body_count = len(spec.stages) - head_count
    layers: list[tuple] = []
    for stage in spec.stages[:body_count]:
        layers.append(
            (
                stage.in_channels,
                stage.out_channels,
                (0.0,) * (stage.out_channels * stage.in_channels * 9),
                (0.0,) * stage.out_channels,
            )
        )
    for stage in spec.stages[body_count:]:
        kernel_size = stage.kernel_size
        layers.append(
            (
                stage.in_channels,
                stage.out_channels,
                (0.0,) * (
                    stage.out_channels
                    * stage.in_channels
                    * kernel_size
                    * kernel_size
                ),
                (0.0,) * stage.out_channels,
            )
        )
    return layers


def _blob_bytes(blob: int) -> bytes:
    if not blob:
        return b""
    object_ptr = ctypes.cast(blob, ctypes.POINTER(ctypes.c_void_p))
    vtable = ctypes.cast(object_ptr[0], ctypes.POINTER(ctypes.c_void_p))
    get_size = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vtable[4])
    get_buffer = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vtable[3])
    release = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
    data = ctypes.string_at(get_buffer(blob), get_size(blob))
    release(blob)
    return data


def _compile_magpie_pass(hlsl: str, pass_index: int) -> str:
    hlsl = hlsl.replace("\r\n", "\n").replace("\r", "\n")
    header, remainder = hlsl.split("//!PASS 1", 1)
    blocks = re.split(r"(?=//!PASS \d+)", "//!PASS 1" + remainder)
    block = next(
        item for item in blocks if item.startswith(f"//!PASS {pass_index}")
    )
    output_match = re.search(r"^//!OUT (.+)$", block, re.MULTILINE)
    input_match = re.search(r"^//!IN (.+)$", block, re.MULTILINE)
    assert output_match is not None
    assert input_match is not None
    inputs = tuple(
        value.strip() for value in input_match.group(1).split(",")
    )
    outputs = tuple(
        value.strip() for value in output_match.group(1).split(",")
    )
    block_match = re.search(
        r"^//!BLOCK_SIZE (\d+)(?:,\s*(\d+))?$",
        block,
        re.MULTILINE,
    )
    assert block_match is not None
    block_width = int(block_match.group(1))
    block_height = int(block_match.group(2) or block_width)
    active_textures = set(inputs) | set(outputs)
    header = re.sub(r"^#include .+$", "", header, flags=re.MULTILINE)

    def declare_texture(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in active_textures:
            return ""
        kind = "RWTexture2D" if name in outputs else "Texture2D"
        return f"{kind}<float4> {name};"

    header = re.sub(
        r"^Texture2D (\w+);$",
        declare_texture,
        header,
        flags=re.MULTILINE,
    )
    scalar_type = "min16float" if "#define NGU_ACC MF\n" in hlsl else "float"
    prelude = D3D_PRELUDE.replace("@MAGPIE_FLOAT@", scalar_type)
    source = (
        prelude
        + header
        + block
        + f"""
[numthreads(64, 1, 1)]
void main(uint3 groupThread : SV_GroupThreadID, uint3 groupId : SV_GroupID) {{
    Pass{pass_index}(
        groupId.xy * uint2({block_width}, {block_height}),
        groupThread
    );
}}
"""
    ).encode("utf-8")

    compiler = ctypes.WinDLL("d3dcompiler_47.dll").D3DCompile
    compiler.argtypes = (
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    )
    compiler.restype = ctypes.c_long
    code = ctypes.c_void_p()
    error = ctypes.c_void_p()
    result = compiler(
        source,
        len(source),
        b"generated-magpie.hlsl",
        None,
        None,
        b"main",
        b"cs_5_0",
        0x800,
        0,
        ctypes.byref(code),
        ctypes.byref(error),
    )
    message = _blob_bytes(error.value).decode("utf-8", errors="replace")
    _blob_bytes(code.value)
    assert result >= 0, message
    return message


def _exported_layer(source: torch.Tensor, layer: tuple) -> torch.Tensor:
    ci, co, weight_values, bias_values = layer
    weight = torch.tensor(weight_values).reshape(co, ci, 3, 3)
    bias = torch.tensor(bias_values)
    return F.leaky_relu(
        F.conv2d(
            F.pad(source, (1, 1, 1, 1), mode="replicate"),
            weight,
            bias,
        ),
        negative_slope=0.1,
    )


def _exported_body(source: torch.Tensor, layers: list[tuple]) -> torch.Tensor:
    features = source
    for layer in layers:
        features = _exported_layer(features, layer)
    return features


def _exported_fused_pair(
    source: torch.Tensor,
    first_layer: tuple,
    second_layer: tuple,
) -> torch.Tensor:
    first = _exported_layer(source, first_layer)
    height, width = first.shape[-2:]
    _, output_channels, weight_values, bias_values = second_layer
    output = torch.empty(
        1,
        output_channels,
        height,
        width,
        dtype=source.dtype,
    )
    input_channels = first.shape[1]
    for block_y in range(0, height, 8):
        for block_x in range(0, width, 8):
            mid_tile = torch.empty(
                input_channels,
                10,
                10,
                dtype=source.dtype,
            )
            for local_y in range(10):
                source_y = min(max(block_y + local_y - 1, 0), height - 1)
                for local_x in range(10):
                    source_x = min(max(block_x + local_x - 1, 0), width - 1)
                    mid_tile[:, local_y, local_x] = first[
                        0,
                        :,
                        source_y,
                        source_x,
                    ]
            for local_y in range(min(8, height - block_y)):
                for local_x in range(min(8, width - block_x)):
                    for output_channel in range(output_channels):
                        total = bias_values[output_channel]
                        for kernel_y in range(3):
                            for kernel_x in range(3):
                                tap = kernel_y * 3 + kernel_x
                                for input_channel in range(input_channels):
                                    weight_index = (
                                        (
                                            output_channel
                                            * input_channels
                                            + input_channel
                                        )
                                        * 9
                                        + tap
                                    )
                                    total += (
                                        mid_tile[
                                            input_channel,
                                            local_y + kernel_y,
                                            local_x + kernel_x,
                                        ].item()
                                        * weight_values[weight_index]
                                    )
                        output[
                            0,
                            output_channel,
                            block_y + local_y,
                            block_x + local_x,
                        ] = max(total, total * 0.1)
    return output


def _exported_fused_body(
    source: torch.Tensor,
    layers: list[tuple],
) -> torch.Tensor:
    features = source
    if len(layers) in (3, 5):
        features = _exported_fused_pair(
            features,
            layers[0],
            layers[1],
        )
        features = _exported_layer(features, layers[2])
        next_index = 3
    else:
        next_index = 0
    for index in range(next_index, len(layers), 2):
        features = _exported_fused_pair(
            features,
            layers[index],
            layers[index + 1],
        )
    return features


def _exported_luma(
    source: torch.Tensor,
    layers: list[tuple],
    is_aa: bool,
    *,
    fused_body: bool = False,
) -> torch.Tensor:
    head_count = 3 if is_aa else 1
    body = layers[:-head_count]
    heads = layers[-head_count:]
    features = (
        _exported_fused_body(source, body)
        if fused_body
        else _exported_body(source, body)
    )
    height, width = source.shape[-2:]
    output = torch.empty(1, 1, height * 2, width * 2)

    for y in range(height * 2):
        for x in range(width * 2):
            input_y, input_x = y // 2, x // 2
            phase_x, phase_y = x & 1, y & 1
            if is_aa:
                origin = source[
                    0, 0, min(input_y, height - 1), min(input_x, width - 1)
                ].item()
                if (phase_x, phase_y) == (0, 0):
                    value = origin
                else:
                    selected = EXPORT["aa_head_source"](phase_x, phase_y)
                    assert selected is not None
                    weight_index, bias_index = selected
                    ci, _, weight_values, _ = heads[weight_index]
                    weight = torch.tensor(weight_values).reshape(1, ci, 3, 3)
                    bias = heads[bias_index][3][0]
                    correction = F.conv2d(
                        F.pad(features, (1, 1, 1, 1), mode="replicate"),
                        weight,
                        torch.tensor([bias]),
                    )[0, 0, input_y, input_x].item()
                    east = source[
                        0, 0, input_y, min(input_x + 1, width - 1)
                    ].item()
                    south = source[
                        0, 0, min(input_y + 1, height - 1), input_x
                    ].item()
                    if phase_y == 0:
                        value = (origin + east) * 0.5 + correction
                    elif phase_x == 0:
                        value = (origin + south) * 0.5 + correction
                    else:
                        southeast = source[
                            0,
                            0,
                            min(input_y + 1, height - 1),
                            min(input_x + 1, width - 1),
                        ].item()
                        value = (
                            origin + east + south + southeast
                        ) * 0.25 + correction
                output[0, 0, y, x] = value
                continue

            baseline = 0.0
            for y_offset, y_coefficient, _ in EXPORT["baseline_axis_taps"](
                phase_y
            ):
                horizontal = 0.0
                source_y = min(max(input_y + y_offset, 0), height - 1)
                for x_offset, x_coefficient, _ in EXPORT["baseline_axis_taps"](
                    phase_x
                ):
                    source_x = min(max(input_x + x_offset, 0), width - 1)
                    horizontal += (
                        source[0, 0, source_y, source_x].item() * x_coefficient
                    )
                baseline += horizontal * y_coefficient

            residual = heads[0][3][0]
            for kernel_y, kernel_x in EXPORT["residual_kernel_taps"](
                phase_x,
                phase_y,
            ):
                feature_y = min(
                    max((y + 1 - kernel_y) // 2, 0),
                    height - 1,
                )
                feature_x = min(
                    max((x + 1 - kernel_x) // 2, 0),
                    width - 1,
                )
                for channel in range(heads[0][0]):
                    residual += (
                        features[0, channel, feature_y, feature_x].item()
                        * heads[0][2][
                            channel * 16 + kernel_y * 4 + kernel_x
                        ]
                    )
            output[0, 0, y, x] = baseline + residual
    return output


@pytest.mark.parametrize(
    ("mode", "quality"),
    (
        ("sharp", "low"),
        ("soft", "medium"),
        ("standard", "high"),
        ("sharp", "very_high"),
        ("aa", "low"),
        ("aa", "very_high"),
    ),
)
@pytest.mark.parametrize("native_fp16", (False, True))
def test_render_has_valid_magpie_v4_pass_contract(
    tmp_path: Path,
    mode: str,
    quality: str,
    native_fp16: bool,
) -> None:
    checkpoint = save_synthetic(tmp_path, mode, quality)
    model, layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    plan = EXPORT["build_plan"](layers, model.is_aa)
    hlsl = EXPORT["render"](
        model.model_id,
        layers,
        model.is_aa,
        native_fp16,
        "TestEffect",
    )

    assert not hlsl.startswith("\ufeff")
    assert "\n" not in hlsl.replace("\r\n", "")
    assert hlsl.startswith(
        "// MIT License\r\n"
        "// Copyright (c) 2026, hooke007\r\n"
        "\r\n"
        "\r\n"
        "//!MAGPIE EFFECT\r\n"
    )
    assert "// Shader:" not in hlsl
    assert "//!MAGPIE EFFECT\r\n//!VERSION 4" in hlsl
    assert "//!USE MulAdd\r\n//!CAPABILITY FP16" in hlsl
    assert hlsl.count("//!FORMAT R16G16B16A16_FLOAT") == len(plan.texture_names)
    expected_passes = {
        3: 1,
        5: 2,
        6: 4,
        8: 5,
    }[len(model.body)]
    assert hlsl.count("//!PASS ") == expected_passes == plan.pass_count
    assert hlsl.count("//!OUT OUTPUT") == 1
    output_writes = 4 if plan.final_body_stages else 1
    assert hlsl.count("OUTPUT[") == output_writes
    assert hlsl.count(" = MF4(mul(nguYuvToRgb") == output_writes
    assert hlsl.count("INPUT.SampleLevel(samLinear") == output_writes
    accumulator = "MF" if native_fp16 else "float"
    assert f"#define NGU_ACC {accumulator}\r\n" in hlsl

    pass_blocks = re.split(r"(?=//!PASS )", hlsl)[1:]
    assert len(pass_blocks) == plan.pass_count
    assert all("TestEffect" not in block.split("\r\n", 4)[1] for block in pass_blocks)
    pass_offsets = [
        match.start()
        for match in re.finditer(r"//!PASS ", hlsl)
    ]
    assert all(
        hlsl[offset - 4:offset] == "\r\n\r\n"
        for offset in pass_offsets[1:]
    )
    assert sum(
        "float NguInputLuma(" in block
        for block in pass_blocks
    ) == (1 if len(model.body) == 3 else 2)
    assert all(
        "NguInputLuma(" not in block
        for block in pass_blocks[1:-1]
    )
    assert all(
        "groupshared NGU_ACC4 nguMidFeatureTile" in block
        or "groupshared NGU_ACC4 nguTripleStage1Tile" in block
        for block in pass_blocks[:-1]
    )
    if plan.final_body_stages:
        final_stage = plan.final_body_stages[-1]
        assert "groupshared NGU_ACC4 nguFinalStage" in pass_blocks[-1]
        assert f"stage{len(plan.final_body_stages) - 1}Coord" in pass_blocks[-1]
        assert final_stage == len(model.body) - 1
    else:
        assert "firstCoord = NguClampInput" in pass_blocks[0]
    for pass_index, block in enumerate(pass_blocks, start=1):
        is_fused_final = (
            pass_index == plan.pass_count
            and bool(plan.final_body_stages)
        )
        expected_block = 16 if is_fused_final else 8
        assert f"//!BLOCK_SIZE {expected_block}, {expected_block}" in block
    assert all("//!NUM_THREADS 64" in block for block in pass_blocks)
    assert all("OUTPUT[" not in block for block in pass_blocks[:-1])
    assert "GetOutputPt()" in pass_blocks[-1]
    assert "nguRgbToUv" in pass_blocks[-1]
    assert "nguYuvToRgb" in pass_blocks[-1]
    assert ("AA and chroma" in pass_blocks[-1]) is model.is_aa


def test_all_audited_model_shapes_have_a_complete_plan() -> None:
    for spec in load_catalog().models:
        layers = catalog_layers(spec)
        plan = EXPORT["build_plan"](layers, spec.is_aa)
        body_count = len(spec.stages) - (3 if spec.is_aa else 1)
        assert plan.pass_count == {
            3: 1,
            5: 2,
            6: 4,
            8: 5,
        }[body_count]
        assert all(
            body_pass.stage_count in (2, 3)
            for body_pass in plan.body
        )
        assert all(len(body_pass.outputs) <= 8 for body_pass in plan.body)
        assert plan.final_inputs[-1] == "INPUT"
        assert bool(plan.final_body_stages) == (body_count in (3, 5))
        assert len(plan.texture_names) == {
            3: 0,
            5: 2,
            6: 6,
            8: 8,
        }[body_count]


@pytest.mark.skipif(os.name != "nt", reason="需要 Windows D3DCompiler")
@pytest.mark.parametrize(
    ("mode", "quality", "native_fp16"),
    (
        ("sharp", "low", False),
        ("aa", "medium", True),
        ("sharp", "high", False),
        ("aa", "very_high", True),
    ),
)
def test_generated_v4_passes_compile_as_cs_5_0(
    tmp_path: Path,
    mode: str,
    quality: str,
    native_fp16: bool,
) -> None:
    try:
        ctypes.WinDLL("d3dcompiler_47.dll")
    except OSError as exc:
        pytest.skip(f"d3dcompiler_47.dll 不可用：{exc}")
    checkpoint = save_synthetic(tmp_path, mode, quality)
    model, layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    hlsl = EXPORT["render"](
        model.model_id,
        layers,
        model.is_aa,
        native_fp16,
    )
    plan = EXPORT["build_plan"](layers, model.is_aa)
    for pass_index in range(1, plan.pass_count + 1):
        assert "warning" not in _compile_magpie_pass(
            hlsl,
            pass_index,
        ).lower()


def test_residual_taps_match_transposed_head_mapping() -> None:
    torch.manual_seed(19)
    height, width = 3, 4
    channels = 8
    features = torch.randn(1, channels, height, width)
    weight = torch.randn(1, channels, 4, 4)
    bias = torch.randn(1)
    expected = transposed_residual(features, weight, bias)

    actual = torch.empty_like(expected)
    for y in range(height * 2):
        for x in range(width * 2):
            total = bias[0].item()
            for kernel_y, kernel_x in EXPORT["residual_kernel_taps"](
                x & 1,
                y & 1,
            ):
                source_y = min(max((y + 1 - kernel_y) // 2, 0), height - 1)
                source_x = min(max((x + 1 - kernel_x) // 2, 0), width - 1)
                for channel in range(channels):
                    total += (
                        features[0, channel, source_y, source_x].item()
                        * weight[0, channel, kernel_y, kernel_x].item()
                    )
            actual[0, 0, y, x] = total
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-5)


def test_aa_head_lane_mapping_matches_packed_model_order() -> None:
    assert EXPORT["aa_head_source"](0, 0) is None
    assert EXPORT["aa_head_source"](1, 0) == (0, 1)
    assert EXPORT["aa_head_source"](0, 1) == (1, 0)
    assert EXPORT["aa_head_source"](1, 1) == (2, 2)


@pytest.mark.parametrize("mode", ("sharp", "aa"))
@pytest.mark.parametrize("quality", ("low", "medium", "high", "very_high"))
def test_exported_luma_math_matches_pytorch_model(
    tmp_path: Path,
    mode: str,
    quality: str,
) -> None:
    checkpoint = save_synthetic(tmp_path, mode, quality)
    model, layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    torch.manual_seed(37)
    source = torch.randn(1, 1, 3, 4)

    with torch.no_grad():
        expected = model.strict_forward(source)
    actual = _exported_luma(
        source,
        layers,
        model.is_aa,
        fused_body=True,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-5)


def test_fp16_changes_literals_without_changing_pass_plan(tmp_path: Path) -> None:
    checkpoint = save_synthetic(tmp_path, "sharp", "high")
    _, fp32_layers = EXPORT["load_pth_layers"](checkpoint, "fp32")
    _, fp16_layers = EXPORT["load_pth_layers"](checkpoint, "fp16")
    fp32 = EXPORT["render"]("sharp_2x_high", fp32_layers, False)
    fp16 = EXPORT["render"]("sharp_2x_high", fp16_layers, False)

    assert EXPORT["build_plan"](fp32_layers, False) == EXPORT["build_plan"](
        fp16_layers,
        False,
    )
    assert fp32.count("//!PASS ") == fp16.count("//!PASS ")
    assert fp32 != fp16
    value = tuple(fp16_layers[0][3][:4])
    literal = "NGU_ACC4(" + ", ".join(
        EXPORT["_hlsl_float"](item) for item in value
    ) + ")"
    assert literal in fp16


def test_export_cli_writes_hlsl_and_protects_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = save_synthetic(tmp_path, "sharp", "low")
    output = tmp_path / "magpie-effects" / "student.hlsl"

    assert EXPORT["main"](
        [
            str(checkpoint),
            "--output",
            str(output),
            "--shader-name",
            "StudentTest",
            "--precision",
            "fp16",
            "--native-fp16",
        ]
    ) == 0
    first = output.read_bytes()
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == str(output.resolve())
    assert report["precision"] == "fp16"
    assert report["native_fp16"] is True
    assert report["pass_count"] == 1
    assert report["model"]["id"] == "sharp_2x_low"
    assert not first.startswith(b"\xef\xbb\xbf")
    decoded = first.decode("utf-8")
    assert "\n" not in decoded.replace("\r\n", "")
    assert report["size_bytes"] == len(first)
    assert first.endswith(b"\r\n\r\n")

    assert EXPORT["main"]([str(checkpoint), "--output", str(output)]) == 1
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
