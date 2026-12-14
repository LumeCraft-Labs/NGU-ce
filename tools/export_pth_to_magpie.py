#!/usr/bin/env python3
"""将项目 pth checkpoint 导出为 MagpieFX v4 HLSL effect。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING

from ngu_pytorch.ops import BASELINE_A, BASELINE_B, BASELINE_C, BASELINE_D
from ngu_pytorch.shader_export import (
    ShaderLayer,
    configure_utf8_stdio,
    load_pth_layers,
    shader_stem_from_id,
)

if TYPE_CHECKING:
    from ngu_pytorch.model import NGU2x


@dataclass(frozen=True)
class BodyPassPlan:
    index: int
    stage_index: int
    stage_count: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class MagpiePlan:
    body: tuple[BodyPassPlan, ...]
    final_body_stages: tuple[int, ...]
    final_inputs: tuple[str, ...]
    texture_names: tuple[str, ...]

    @property
    def pass_count(self) -> int:
        return len(self.body) + 1


def _hlsl_float(value: float) -> str:
    if value == 0.0:
        return "0.0f"
    text = format(value, ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def _hlsl_acc4(values) -> str:
    return "NGU_ACC4(" + ", ".join(_hlsl_float(value) for value in values) + ")"


def _crlf(content: str) -> str:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\n", "\r\n")


def _groups(channels: int) -> int:
    if channels <= 0 or channels % 4:
        raise ValueError(f"Magpie feature 通道数必须是 4 的倍数：{channels}")
    return channels // 4


def _weight(layer: ShaderLayer, out_channel: int, in_channel: int, tap: int) -> float:
    ci = layer[0]
    return layer[2][(out_channel * ci + in_channel) * 9 + tap]


def _head_weight(
    layer: ShaderLayer,
    in_channel: int,
    kernel_y: int,
    kernel_x: int,
) -> float:
    return layer[2][in_channel * 16 + kernel_y * 4 + kernel_x]


def residual_kernel_taps(
    phase_x: int,
    phase_y: int,
) -> tuple[tuple[int, int], ...]:
    if phase_x not in (0, 1) or phase_y not in (0, 1):
        raise ValueError("residual phase 必须是 0 或 1")
    kernel_y_values = (1, 3) if phase_y == 0 else (0, 2)
    kernel_x_values = (1, 3) if phase_x == 0 else (0, 2)
    return tuple(
        (kernel_y, kernel_x)
        for kernel_y in kernel_y_values
        for kernel_x in kernel_x_values
    )


def aa_head_source(
    phase_x: int,
    phase_y: int,
) -> tuple[int, int] | None:
    if (phase_x, phase_y) == (0, 0):
        return None
    if (phase_x, phase_y) == (1, 0):
        return 0, 1
    if (phase_x, phase_y) == (0, 1):
        return 1, 0
    if (phase_x, phase_y) == (1, 1):
        return 2, 2
    raise ValueError("AA phase 必须是 0 或 1")


def baseline_axis_taps(
    phase: int,
) -> tuple[tuple[int, float, str], ...]:
    if phase == 0:
        return (
            (-2, BASELINE_D, "NGU_BASELINE_D"),
            (-1, BASELINE_B, "NGU_BASELINE_B"),
            (0, BASELINE_A, "NGU_BASELINE_A"),
            (1, BASELINE_C, "NGU_BASELINE_C"),
        )
    if phase == 1:
        return (
            (-1, BASELINE_C, "NGU_BASELINE_C"),
            (0, BASELINE_A, "NGU_BASELINE_A"),
            (1, BASELINE_B, "NGU_BASELINE_B"),
            (2, BASELINE_D, "NGU_BASELINE_D"),
        )
    raise ValueError("baseline phase 必须是 0 或 1")


def _validate_layers(layers: list[ShaderLayer], is_aa: bool) -> tuple[list[ShaderLayer], list[ShaderLayer]]:
    head_count = 3 if is_aa else 1
    if len(layers) <= head_count:
        raise ValueError("PTH layer 列表缺少 body 或 head")
    body = layers[:-head_count]
    heads = layers[-head_count:]
    if len(body) not in (3, 5, 6, 8):
        raise ValueError(f"不支持的 NGU body stage 数量：{len(body)}")

    previous_channels = 1
    for index, layer in enumerate(body):
        ci, co, weight, bias = layer
        if ci != previous_channels:
            raise ValueError(f"body.{index} 输入通道与上一层输出不匹配")
        if _groups(co) > 8 or len(weight) != co * ci * 9 or len(bias) != co:
            raise ValueError(f"body.{index} 参数形状无效")
        previous_channels = co

    for index, layer in enumerate(heads):
        ci, co, weight, bias = layer
        expected_kernel = 9 if is_aa else 16
        if (
            ci != previous_channels
            or co != 1
            or len(weight) != ci * expected_kernel
            or len(bias) != 1
        ):
            raise ValueError(f"head.{index} 参数形状无效")
    return body, heads


def build_plan(layers: list[ShaderLayer], is_aa: bool) -> MagpiePlan:
    body, _ = _validate_layers(layers, is_aa)
    if len(body) == 3:
        a_group_count = b_group_count = 0
    elif len(body) == 5:
        a_group_count = _groups(body[2][1])
        b_group_count = 0
    else:
        a_group_count = b_group_count = max(
            _groups(layer[1])
            for layer in body
        )
    a_names = tuple(
        f"nguFeatureA{index}"
        for index in range(a_group_count)
    )
    b_names = tuple(
        f"nguFeatureB{index}"
        for index in range(b_group_count)
    )

    passes: list[BodyPassPlan] = []
    previous: tuple[str, ...] = ("INPUT",)
    if len(body) == 3:
        paired_body_count = 0
        final_body_stages = (0, 1, 2)
    elif len(body) == 5:
        paired_body_count = 3
        final_body_stages = (3, 4)
    else:
        paired_body_count = len(body)
        final_body_stages = ()
    stage_index = 0
    while stage_index < paired_body_count:
        stage_count = 3 if stage_index == 0 and len(body) == 5 else 2
        output_layer = body[stage_index + stage_count - 1]
        output_bank = a_names if len(passes) % 2 == 0 else b_names
        outputs = output_bank[:_groups(output_layer[1])]
        passes.append(
            BodyPassPlan(
                index=len(passes) + 1,
                stage_index=stage_index,
                stage_count=stage_count,
                inputs=previous,
                outputs=outputs,
            )
        )
        previous = outputs
        stage_index += stage_count
    final_inputs = previous if previous == ("INPUT",) else previous + ("INPUT",)
    return MagpiePlan(
        body=tuple(passes),
        final_body_stages=final_body_stages,
        final_inputs=final_inputs,
        texture_names=a_names + b_names,
    )


def _pass_header(
    index: int,
    description: str,
    inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    *,
    block_width: int = 8,
    block_height: int = 8,
) -> str:
    return "\n".join(
        (
            f"//!PASS {index}",
            f"//!DESC {description}",
            f"//!IN {', '.join(inputs)}",
            f"//!OUT {', '.join(outputs)}",
            f"//!BLOCK_SIZE {block_width}, {block_height}",
            "//!NUM_THREADS 64",
            "",
        )
    )


def _emit_effect_header(
    plan: MagpiePlan,
    native_fp16: bool,
) -> str:
    lines = [
        "// MIT License",
        "// Copyright (c) 2026, hooke007",
        "",
        "",
        "//!MAGPIE EFFECT",
        "//!VERSION 4",
        "//!USE MulAdd",
        "//!CAPABILITY FP16",
        "",
        '#include "StubDefs.hlsli"',
        "",
        "//!TEXTURE",
        "Texture2D INPUT;",
        "",
        "//!TEXTURE",
        "//!WIDTH INPUT_WIDTH * 2",
        "//!HEIGHT INPUT_HEIGHT * 2",
        "Texture2D OUTPUT;",
    ]
    for texture in plan.texture_names:
        lines.extend(
            (
                "",
                "//!TEXTURE",
                "//!WIDTH INPUT_WIDTH",
                "//!HEIGHT INPUT_HEIGHT",
                "//!FORMAT R16G16B16A16_FLOAT",
                f"Texture2D {texture};",
            )
        )
    accumulator = "MF" if native_fp16 else "float"
    lines.extend(
        (
            "",
            "//!SAMPLER",
            "//!FILTER LINEAR",
            "//!ADDRESS CLAMP",
            "SamplerState samLinear;",
            "",
            "//!COMMON",
            f"#define NGU_ACC {accumulator}",
            f"#define NGU_ACC2 {accumulator}2",
            f"#define NGU_ACC3 {accumulator}3",
            f"#define NGU_ACC4 {accumulator}4",
            f"#define NGU_BASELINE_A {_hlsl_float(BASELINE_A)}",
            f"#define NGU_BASELINE_B {_hlsl_float(BASELINE_B)}",
            f"#define NGU_BASELINE_C {_hlsl_float(BASELINE_C)}",
            f"#define NGU_BASELINE_D {_hlsl_float(BASELINE_D)}",
            "",
            "static const float2x3 nguRgbToUv = {",
            "    -0.169f, -0.331f, 0.5f,",
            "    0.5f, -0.419f, -0.081f",
            "};",
            "",
            "static const float3x3 nguYuvToRgb = {",
            "    1.0f, -0.00093f, 1.401687f,",
            "    1.0f, -0.3437f, -0.71417f,",
            "    1.0f, 1.77216f, 0.00099f",
            "};",
            "",
            "int2 NguClampInput(int2 coord) {",
            "    return clamp(coord, int2(0, 0), int2(GetInputSize()) - int2(1, 1));",
            "}",
            "",
        )
    )
    return "\n".join(lines)


def _input_luma_helper() -> str:
    return "\n".join(
        (
            "float NguInputLuma(int2 coord) {",
            "    coord = NguClampInput(coord);",
            "    return dot(float3(0.299f, 0.587f, 0.114f), INPUT.Load(int3(coord, 0)).rgb);",
            "}",
            "",
        )
    )


def _emit_single_body_pass(
    plan: BodyPassPlan,
    layer: ShaderLayer,
) -> str:
    ci, co, _, bias = layer
    input_groups = 0 if plan.stage_index == 0 else _groups(ci)
    output_groups = _groups(co)
    lines = [
        _pass_header(
            plan.index,
            f"NGU 2x body {plan.stage_index + 1}",
            plan.inputs,
            plan.outputs,
        ),
    ]
    if plan.stage_index == 0:
        lines.append(_input_luma_helper())
    lines.extend(
        (
            f"void Pass{plan.index}(uint2 blockStart, uint3 threadId) {{",
            "    uint2 gxy = Rmp8x8(threadId.x) + blockStart;",
            "    const uint2 inputSize = GetInputSize();",
            "    if (gxy.x >= inputSize.x || gxy.y >= inputSize.y) {",
            "        return;",
            "    }",
            "    int2 pixel = int2(gxy);",
            "",
        )
    )

    for kernel_y in range(3):
        for kernel_x in range(3):
            suffix = f"{kernel_y}{kernel_x}"
            coord = f"pixel + int2({kernel_x - 1}, {kernel_y - 1})"
            if plan.stage_index == 0:
                lines.append(
                    f"    NGU_ACC sample{suffix} = NGU_ACC(NguInputLuma({coord}));"
                )
                continue
            lines.append(f"    int2 coord{suffix} = NguClampInput({coord});")
            for group, texture in enumerate(plan.inputs):
                lines.append(
                    f"    NGU_ACC4 sample{suffix}_{group} = "
                    f"NGU_ACC4({texture}.Load(int3(coord{suffix}, 0)));"
                )
    lines.append("")

    for output_group in range(output_groups):
        start = output_group * 4
        lines.append(
            f"    NGU_ACC4 target{output_group} = "
            f"{_hlsl_acc4(bias[start:start + 4])};"
        )

    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            suffix = f"{kernel_y}{kernel_x}"
            if plan.stage_index == 0:
                for output_group in range(output_groups):
                    weights = (
                        _weight(layer, output_channel, 0, tap)
                        for output_channel in range(
                            output_group * 4,
                            output_group * 4 + 4,
                        )
                    )
                    lines.append(
                        f"    target{output_group} = mad(sample{suffix}, "
                        f"{_hlsl_acc4(weights)}, target{output_group});"
                    )
                continue
            if input_groups != len(plan.inputs):
                raise ValueError("body pass 输入 texture 数量与通道数不匹配")
            for group in range(input_groups):
                for lane in range(4):
                    input_channel = group * 4 + lane
                    for output_group in range(output_groups):
                        weights = (
                            _weight(layer, output_channel, input_channel, tap)
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        component = ("x", "y", "z", "w")[lane]
                        lines.append(
                            f"    target{output_group} = mad("
                            f"sample{suffix}_{group}.{component}, "
                            f"{_hlsl_acc4(weights)}, target{output_group});"
                        )

    lines.append("")
    for output_group, texture in enumerate(plan.outputs):
        lines.append(
            f"    target{output_group} = max("
            f"target{output_group}, target{output_group} * NGU_ACC(0.1f));"
        )
        lines.append(f"    {texture}[gxy] = target{output_group};")
    lines.extend(("}", ""))
    return "\n".join(lines)


def _emit_fused_body_pass(
    plan: BodyPassPlan,
    stages: list[ShaderLayer],
) -> str:
    if plan.stage_count != 2 or len(stages) != 2:
        raise ValueError("融合 body pass 必须包含两个 stage")
    first, second = stages
    first_groups = _groups(first[1])
    second_groups = _groups(second[1])
    input_groups = 0 if plan.stage_index == 0 else _groups(first[0])
    if plan.stage_index and input_groups != len(plan.inputs):
        raise ValueError("融合 body pass 输入 texture 数量与通道数不匹配")

    lines = [
        _pass_header(
            plan.index,
            f"NGU 2x body {plan.stage_index + 1}-{plan.stage_index + 2}",
            plan.inputs,
            plan.outputs,
        ),
    ]
    if plan.stage_index == 0:
        lines.extend(
            (
                _input_luma_helper(),
                "groupshared float nguInputLumaTile[12 * 12];",
            )
        )
    else:
        lines.append(
            f"groupshared NGU_ACC4 nguInputFeatureTile[12 * 12 * {input_groups}];"
        )
    lines.extend(
        (
            f"groupshared NGU_ACC4 nguMidFeatureTile[10 * 10 * {first_groups}];",
            "",
            f"void Pass{plan.index}(uint2 blockStart, uint3 threadId) {{",
            "    const uint tid = threadId.x;",
            "    for (uint loadIndex = tid; loadIndex < 12 * 12; loadIndex += 64) {",
            "        uint2 local = uint2(loadIndex % 12, loadIndex / 12);",
            "        int2 coord = NguClampInput(int2(blockStart) + int2(local) - int2(2, 2));",
        )
    )
    if plan.stage_index == 0:
        lines.append(
            "        nguInputLumaTile[loadIndex] = NguInputLuma(coord);"
        )
    else:
        for group, texture in enumerate(plan.inputs):
            lines.append(
                f"        nguInputFeatureTile[{group} * 12 * 12 + loadIndex] = "
                f"NGU_ACC4({texture}.Load(int3(coord, 0)));"
            )
    lines.extend(
        (
            "    }",
            "    GroupMemoryBarrierWithGroupSync();",
            "",
            "    for (uint midIndex = tid; midIndex < 10 * 10; midIndex += 64) {",
            "        uint2 local = uint2(midIndex % 10, midIndex / 10);",
            "        int2 firstCoord = NguClampInput("
            "int2(blockStart) + int2(local) - int2(1, 1));",
            "        int2 firstInput = firstCoord - int2(blockStart) + int2(1, 1);",
        )
    )
    for group in range(first_groups):
        lines.append(
            f"        NGU_ACC4 firstTarget{group} = "
            f"{_hlsl_acc4(first[3][group * 4:group * 4 + 4])};"
        )
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            tile_index = (
                f"(firstInput.y + {kernel_y}) * 12 + "
                f"firstInput.x + {kernel_x}"
            )
            if plan.stage_index == 0:
                for group in range(first_groups):
                    weights = (
                        _weight(first, output_channel, 0, tap)
                        for output_channel in range(group * 4, group * 4 + 4)
                    )
                    lines.append(
                        f"        firstTarget{group} = mad("
                        f"NGU_ACC(nguInputLumaTile[{tile_index}]), "
                        f"{_hlsl_acc4(weights)}, firstTarget{group});"
                    )
                continue
            for input_group in range(input_groups):
                input_index = f"{input_group} * 12 * 12 + {tile_index}"
                for lane in range(4):
                    input_channel = input_group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    for output_group in range(first_groups):
                        weights = (
                            _weight(
                                first,
                                output_channel,
                                input_channel,
                                tap,
                            )
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        lines.append(
                            f"        firstTarget{output_group} = mad("
                            f"nguInputFeatureTile[{input_index}].{component}, "
                            f"{_hlsl_acc4(weights)}, "
                            f"firstTarget{output_group});"
                        )
    for group in range(first_groups):
        lines.extend(
            (
                f"        firstTarget{group} = max("
                f"firstTarget{group}, firstTarget{group} * NGU_ACC(0.1f));",
                f"        nguMidFeatureTile[{group} * 10 * 10 + midIndex] = "
                f"firstTarget{group};",
            )
        )
    lines.extend(
        (
            "    }",
            "    GroupMemoryBarrierWithGroupSync();",
            "",
            "    uint2 local = Rmp8x8(tid);",
            "    uint2 dest = blockStart + local;",
            "    if (dest.x >= GetInputSize().x || dest.y >= GetInputSize().y) {",
            "        return;",
            "    }",
        )
    )
    for group in range(second_groups):
        lines.append(
            f"    NGU_ACC4 secondTarget{group} = "
            f"{_hlsl_acc4(second[3][group * 4:group * 4 + 4])};"
        )
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            tile_index = f"(local.y + {kernel_y}) * 10 + local.x + {kernel_x}"
            for input_group in range(first_groups):
                for lane in range(4):
                    input_channel = input_group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    for output_group in range(second_groups):
                        weights = (
                            _weight(
                                second,
                                output_channel,
                                input_channel,
                                tap,
                            )
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        lines.append(
                            f"    secondTarget{output_group} = mad("
                            f"nguMidFeatureTile[{input_group} * 10 * 10 + "
                            f"{tile_index}].{component}, "
                            f"{_hlsl_acc4(weights)}, "
                            f"secondTarget{output_group});"
                        )
    for group, texture in enumerate(plan.outputs):
        lines.extend(
            (
                f"    secondTarget{group} = max("
                f"secondTarget{group}, secondTarget{group} * NGU_ACC(0.1f));",
                f"    {texture}[dest] = secondTarget{group};",
            )
        )
    lines.extend(("}", ""))
    return "\n".join(lines)


def _emit_triple_body_pass(
    plan: BodyPassPlan,
    stages: list[ShaderLayer],
) -> str:
    if plan.stage_count != 3 or len(stages) != 3 or plan.stage_index != 0:
        raise ValueError("三层 body 融合当前仅支持首部三个 stage")
    first, second, third = stages
    if first[0] != 1:
        raise ValueError("三层 body 融合的首层必须接收 luma")
    first_groups = _groups(first[1])
    second_groups = _groups(second[1])
    third_groups = _groups(third[1])
    lines = [
        _pass_header(
            plan.index,
            "NGU 2x body 1-3",
            plan.inputs,
            plan.outputs,
        ),
        _input_luma_helper(),
        "groupshared float nguTripleInputLumaTile[14 * 14];",
        f"groupshared NGU_ACC4 nguTripleStage0Tile[12 * 12 * {first_groups}];",
        f"groupshared NGU_ACC4 nguTripleStage1Tile[10 * 10 * {second_groups}];",
        "",
        f"void Pass{plan.index}(uint2 blockStart, uint3 threadId) {{",
        "    const uint tid = threadId.x;",
        "    for (uint loadIndex = tid; loadIndex < 14 * 14; loadIndex += 64) {",
        "        uint2 local = uint2(loadIndex % 14, loadIndex / 14);",
        "        int2 coord = NguClampInput("
        "int2(blockStart) + int2(local) - int2(3, 3));",
        "        nguTripleInputLumaTile[loadIndex] = NguInputLuma(coord);",
        "    }",
        "    GroupMemoryBarrierWithGroupSync();",
        "",
        "    for (uint firstIndex = tid; firstIndex < 12 * 12; "
        "firstIndex += 64) {",
        "        uint2 local = uint2(firstIndex % 12, firstIndex / 12);",
        "        int2 firstCoord = NguClampInput("
        "int2(blockStart) + int2(local) - int2(2, 2));",
        "        int2 firstInput = firstCoord - int2(blockStart) + int2(2, 2);",
    ]
    for group in range(first_groups):
        lines.append(
            f"        NGU_ACC4 firstTarget{group} = "
            f"{_hlsl_acc4(first[3][group * 4:group * 4 + 4])};"
        )
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            tile_index = (
                f"(firstInput.y + {kernel_y}) * 14 + "
                f"firstInput.x + {kernel_x}"
            )
            for output_group in range(first_groups):
                weights = (
                    _weight(first, output_channel, 0, tap)
                    for output_channel in range(
                        output_group * 4,
                        output_group * 4 + 4,
                    )
                )
                lines.append(
                    f"        firstTarget{output_group} = mad("
                    f"NGU_ACC(nguTripleInputLumaTile[{tile_index}]), "
                    f"{_hlsl_acc4(weights)}, firstTarget{output_group});"
                )
    for group in range(first_groups):
        lines.extend(
            (
                f"        firstTarget{group} = max("
                f"firstTarget{group}, firstTarget{group} * NGU_ACC(0.1f));",
                f"        nguTripleStage0Tile[{group} * 12 * 12 + "
                f"firstIndex] = firstTarget{group};",
            )
        )
    lines.extend(
        (
            "    }",
            "    GroupMemoryBarrierWithGroupSync();",
            "",
            "    for (uint secondIndex = tid; secondIndex < 10 * 10; "
            "secondIndex += 64) {",
            "        uint2 local = uint2(secondIndex % 10, secondIndex / 10);",
            "        int2 secondCoord = NguClampInput("
            "int2(blockStart) + int2(local) - int2(1, 1));",
            "        int2 secondInput = secondCoord - int2(blockStart) + int2(1, 1);",
        )
    )
    for group in range(second_groups):
        lines.append(
            f"        NGU_ACC4 secondTarget{group} = "
            f"{_hlsl_acc4(second[3][group * 4:group * 4 + 4])};"
        )
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            tile_index = (
                f"(secondInput.y + {kernel_y}) * 12 + "
                f"secondInput.x + {kernel_x}"
            )
            for input_group in range(first_groups):
                for lane in range(4):
                    input_channel = input_group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    for output_group in range(second_groups):
                        weights = (
                            _weight(
                                second,
                                output_channel,
                                input_channel,
                                tap,
                            )
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        lines.append(
                            f"        secondTarget{output_group} = mad("
                            f"nguTripleStage0Tile[{input_group} * 12 * 12 + "
                            f"{tile_index}].{component}, "
                            f"{_hlsl_acc4(weights)}, "
                            f"secondTarget{output_group});"
                        )
    for group in range(second_groups):
        lines.extend(
            (
                f"        secondTarget{group} = max("
                f"secondTarget{group}, secondTarget{group} * NGU_ACC(0.1f));",
                f"        nguTripleStage1Tile[{group} * 10 * 10 + "
                f"secondIndex] = secondTarget{group};",
            )
        )
    lines.extend(
        (
            "    }",
            "    GroupMemoryBarrierWithGroupSync();",
            "",
            "    uint2 local = Rmp8x8(tid);",
            "    uint2 dest = blockStart + local;",
            "    if (dest.x >= GetInputSize().x || dest.y >= GetInputSize().y) {",
            "        return;",
            "    }",
        )
    )
    for group in range(third_groups):
        lines.append(
            f"    NGU_ACC4 thirdTarget{group} = "
            f"{_hlsl_acc4(third[3][group * 4:group * 4 + 4])};"
        )
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            tile_index = f"(local.y + {kernel_y}) * 10 + local.x + {kernel_x}"
            for input_group in range(second_groups):
                for lane in range(4):
                    input_channel = input_group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    for output_group in range(third_groups):
                        weights = (
                            _weight(
                                third,
                                output_channel,
                                input_channel,
                                tap,
                            )
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        lines.append(
                            f"    thirdTarget{output_group} = mad("
                            f"nguTripleStage1Tile[{input_group} * 10 * 10 + "
                            f"{tile_index}].{component}, "
                            f"{_hlsl_acc4(weights)}, "
                            f"thirdTarget{output_group});"
                        )
    for group, texture in enumerate(plan.outputs):
        lines.extend(
            (
                f"    thirdTarget{group} = max("
                f"thirdTarget{group}, thirdTarget{group} * NGU_ACC(0.1f));",
                f"    {texture}[dest] = thirdTarget{group};",
            )
        )
    lines.extend(("}", ""))
    return "\n".join(lines)


def _emit_baseline_branch(
    phase_x: int,
    phase_y: int,
    *,
    indent: str,
) -> list[str]:
    x_taps = baseline_axis_taps(phase_x)
    y_taps = baseline_axis_taps(phase_y)
    lines: list[str] = []
    for row, (y_offset, _, _) in enumerate(y_taps):
        lines.append(f"{indent}float horizontal{row} = 0.0f;")
        for x_offset, _, coefficient in x_taps:
            lines.append(
                f"{indent}horizontal{row} += NguInputLuma("
                f"inputPixel + int2({x_offset}, {y_offset})) * {coefficient};"
            )
    lines.append(f"{indent}baseline = 0.0f;")
    for row, (_, _, coefficient) in enumerate(y_taps):
        lines.append(f"{indent}baseline += horizontal{row} * {coefficient};")
    return lines


def _emit_residual_branch(
    layer: ShaderLayer,
    textures: tuple[str, ...],
    phase_x: int,
    phase_y: int,
    *,
    indent: str,
) -> list[str]:
    lines = [
        f"{indent}residual = NGU_ACC({_hlsl_float(layer[3][0])});",
    ]
    for kernel_y, kernel_x in residual_kernel_taps(phase_x, phase_y):
        suffix = f"{kernel_y}{kernel_x}"
        lines.append(
            f"{indent}int2 headCoord{suffix} = NguClampInput(int2("
            f"(int(gxy.x) + 1 - {kernel_x}) >> 1, "
            f"(int(gxy.y) + 1 - {kernel_y}) >> 1));"
        )
        for group, texture in enumerate(textures):
            lines.append(
                f"{indent}NGU_ACC4 headSample{suffix}_{group} = NGU_ACC4("
                f"{texture}.Load(int3(headCoord{suffix}, 0)));"
            )
            for lane in range(4):
                input_channel = group * 4 + lane
                component = ("x", "y", "z", "w")[lane]
                weight = _head_weight(
                    layer,
                    input_channel,
                    kernel_y,
                    kernel_x,
                )
                lines.append(
                    f"{indent}residual = mad("
                    f"headSample{suffix}_{group}.{component}, "
                    f"NGU_ACC({_hlsl_float(weight)}), residual);"
                )
    return lines


def _phase_condition(phase_x: int, phase_y: int, *, first: bool = False) -> str:
    x_test = "== 0u" if phase_x == 0 else "!= 0u"
    y_test = "== 0u" if phase_y == 0 else "!= 0u"
    prefix = "if" if first else "else if"
    return (
        f"{prefix} ((gxy.x & 1u) {x_test} && "
        f"(gxy.y & 1u) {y_test})"
    )


def _emit_residual_final_pass(
    index: int,
    inputs: tuple[str, ...],
    layer: ShaderLayer,
) -> str:
    feature_inputs = inputs[:-1]
    lines = [
        _pass_header(
            index,
            "NGU 2x residual and chroma",
            inputs,
            ("OUTPUT",),
        ),
        _input_luma_helper(),
        f"void Pass{index}(uint2 blockStart, uint3 threadId) {{",
        "    uint2 gxy = Rmp8x8(threadId.x) + blockStart;",
        "    if (gxy.x >= GetOutputSize().x || gxy.y >= GetOutputSize().y) {",
        "        return;",
        "    }",
        "    int2 inputPixel = int2(gxy >> 1);",
        "    NGU_ACC residual = NGU_ACC(0.0f);",
        "    float baseline = 0.0f;",
    ]
    for branch, (phase_x, phase_y) in enumerate(
        ((0, 0), (1, 0), (0, 1), (1, 1)),
    ):
        lines.append(
            f"    {_phase_condition(phase_x, phase_y, first=branch == 0)} {{"
        )
        lines.extend(
            _emit_baseline_branch(
                phase_x,
                phase_y,
                indent="        ",
            )
        )
        lines.extend(
            _emit_residual_branch(
                layer,
                feature_inputs,
                phase_x,
                phase_y,
                indent="        ",
            )
        )
        lines.append("    }")
    lines.extend(
        (
            "    float newLuma = baseline + float(residual);",
            "    float2 outputPos = (float2(gxy) + 0.5f) * GetOutputPt();",
            "    float3 inputRgb = INPUT.SampleLevel(samLinear, outputPos, 0).rgb;",
            "    float2 originUv = mul(nguRgbToUv, inputRgb);",
            "    OUTPUT[gxy] = MF4(mul(nguYuvToRgb, float3(newLuma, originUv)), 1.0f);",
            "}",
            "",
        )
    )
    return "\n".join(lines)


def _emit_aa_correlation(
    weight_layer: ShaderLayer,
    bias: float,
    textures: tuple[str, ...],
    variable: str,
    *,
    indent: str,
) -> list[str]:
    lines = [f"{indent}NGU_ACC {variable} = NGU_ACC({_hlsl_float(bias)});"]
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            suffix = f"{kernel_y}{kernel_x}"
            lines.append(
                f"{indent}int2 aaCoord{suffix} = NguClampInput("
                f"inputPixel + int2({kernel_x - 1}, {kernel_y - 1}));"
            )
            for group, texture in enumerate(textures):
                sample = f"aaSample{suffix}_{group}"
                lines.append(
                    f"{indent}NGU_ACC4 {sample} = NGU_ACC4("
                    f"{texture}.Load(int3(aaCoord{suffix}, 0)));"
                )
                for lane in range(4):
                    input_channel = group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    lines.append(
                        f"{indent}{variable} = mad("
                        f"{sample}.{component}, "
                        f"NGU_ACC({_hlsl_float(_weight(weight_layer, 0, input_channel, tap))}), "
                        f"{variable});"
                    )
    return lines


def _emit_aa_final_pass(
    index: int,
    inputs: tuple[str, ...],
    heads: list[ShaderLayer],
) -> str:
    feature_inputs = inputs[:-1]
    east_source = aa_head_source(1, 0)
    south_source = aa_head_source(0, 1)
    diagonal_source = aa_head_source(1, 1)
    assert east_source is not None
    assert south_source is not None
    assert diagonal_source is not None
    east_weight, east_bias = east_source
    south_weight, south_bias = south_source
    diagonal_weight, diagonal_bias = diagonal_source
    lines = [
        _pass_header(
            index,
            "NGU 2x AA and chroma",
            inputs,
            ("OUTPUT",),
        ),
        _input_luma_helper(),
        f"void Pass{index}(uint2 blockStart, uint3 threadId) {{",
        "    uint2 gxy = Rmp8x8(threadId.x) + blockStart;",
        "    if (gxy.x >= GetOutputSize().x || gxy.y >= GetOutputSize().y) {",
        "        return;",
        "    }",
        "    int2 inputPixel = int2(gxy >> 1);",
        "    float origin = NguInputLuma(inputPixel);",
        "    float east = NguInputLuma(inputPixel + int2(1, 0));",
        "    float south = NguInputLuma(inputPixel + int2(0, 1));",
        "    float southeast = NguInputLuma(inputPixel + int2(1, 1));",
        "    float newLuma = origin;",
        "    if ((gxy.x & 1u) != 0u && (gxy.y & 1u) == 0u) {",
    ]
    lines.extend(
        _emit_aa_correlation(
            heads[east_weight],
            heads[east_bias][3][0],
            feature_inputs,
            "eastCorrection",
            indent="        ",
        )
    )
    lines.extend(
        (
            "        newLuma = (origin + east) * 0.5f + float(eastCorrection);",
            "    } else if ((gxy.x & 1u) == 0u && (gxy.y & 1u) != 0u) {",
        )
    )
    lines.extend(
        _emit_aa_correlation(
            heads[south_weight],
            heads[south_bias][3][0],
            feature_inputs,
            "southCorrection",
            indent="        ",
        )
    )
    lines.extend(
        (
            "        newLuma = (origin + south) * 0.5f + float(southCorrection);",
            "    } else if ((gxy.x & 1u) != 0u && (gxy.y & 1u) != 0u) {",
        )
    )
    lines.extend(
        _emit_aa_correlation(
            heads[diagonal_weight],
            heads[diagonal_bias][3][0],
            feature_inputs,
            "diagonalCorrection",
            indent="        ",
        )
    )
    lines.extend(
        (
            "        newLuma = (origin + east + south + southeast) * 0.25f",
            "            + float(diagonalCorrection);",
            "    }",
            "    float2 outputPos = (float2(gxy) + 0.5f) * GetOutputPt();",
            "    float3 inputRgb = INPUT.SampleLevel(samLinear, outputPos, 0).rgb;",
            "    float2 originUv = mul(nguRgbToUv, inputRgb);",
            "    OUTPUT[gxy] = MF4(mul(nguYuvToRgb, float3(newLuma, originUv)), 1.0f);",
            "}",
            "",
        )
    )
    return "\n".join(lines)


def _emit_fused_feature_tile_setup(
    layers: list[ShaderLayer],
    pass_inputs: tuple[str, ...],
) -> tuple[list[str], list[str], str]:
    layer_count = len(layers)
    if layer_count not in (1, 2, 3):
        raise ValueError("融合 final pass 只支持 1–3 个 body stage")
    luma_input = layers[0][0] == 1 and pass_inputs == ("INPUT",)
    textures = () if luma_input else pass_inputs[:-1]
    input_groups = 0 if luma_input else _groups(layers[0][0])
    if not luma_input and input_groups != len(textures):
        raise ValueError("融合 final pass 输入 texture 数量与通道数不匹配")
    input_size = 10 + 2 * layer_count
    stage_sizes = [
        10 + 2 * (layer_count - 1 - stage_index)
        for stage_index in range(layer_count)
    ]
    stage_names = [
        f"nguFinalStage{stage_index}Tile"
        for stage_index in range(layer_count)
    ]
    declarations = []
    if luma_input:
        declarations.append(
            f"groupshared float nguFinalInputLumaTile["
            f"{input_size} * {input_size}];"
        )
    else:
        declarations.append(
            f"groupshared NGU_ACC4 nguFinalInputTile["
            f"{input_size} * {input_size} * {input_groups}];"
        )
    for layer, stage_size, stage_name in zip(
        layers,
        stage_sizes,
        stage_names,
    ):
        declarations.append(
            f"groupshared NGU_ACC4 {stage_name}["
            f"{stage_size} * {stage_size} * {_groups(layer[1])}];"
        )
    declarations.append("")
    lines = [
        "    const uint tid = threadId.x;",
        "    const int2 lrBlockStart = int2(blockStart >> 1);",
        f"    for (uint loadIndex = tid; loadIndex < "
        f"{input_size} * {input_size}; loadIndex += 64) {{",
        f"        uint2 local = uint2("
        f"loadIndex % {input_size}, loadIndex / {input_size});",
        "        int2 coord = NguClampInput("
        f"lrBlockStart + int2(local) - int2({layer_count}, {layer_count}));",
    ]
    if luma_input:
        lines.append(
            "        nguFinalInputLumaTile[loadIndex] = NguInputLuma(coord);"
        )
    else:
        for group, texture in enumerate(textures):
            lines.append(
                f"        nguFinalInputTile[{group} * "
                f"{input_size} * {input_size} + loadIndex] = "
                f"NGU_ACC4({texture}.Load(int3(coord, 0)));"
            )
    lines.extend(("    }", "    GroupMemoryBarrierWithGroupSync();", ""))
    for stage_index, (layer, stage_size, stage_name) in enumerate(
        zip(layers, stage_sizes, stage_names)
    ):
        stage_groups = _groups(layer[1])
        halo = layer_count - 1 - stage_index
        source_halo = layer_count - stage_index
        source_size = (
            input_size
            if stage_index == 0
            else stage_sizes[stage_index - 1]
        )
        source_name = (
            "nguFinalInputTile"
            if stage_index == 0 and not luma_input
            else (
                "nguFinalInputLumaTile"
                if stage_index == 0
                else stage_names[stage_index - 1]
            )
        )
        lines.extend(
            (
                f"    for (uint stage{stage_index}Index = tid; "
                f"stage{stage_index}Index < {stage_size} * {stage_size}; "
                f"stage{stage_index}Index += 64) {{",
                f"        uint2 local = uint2("
                f"stage{stage_index}Index % {stage_size}, "
                f"stage{stage_index}Index / {stage_size});",
                f"        int2 stage{stage_index}Coord = NguClampInput("
                f"lrBlockStart + int2(local) - int2({halo}, {halo}));",
                f"        int2 stage{stage_index}Input = "
                f"stage{stage_index}Coord - lrBlockStart + "
                f"int2({source_halo - 1}, {source_halo - 1});",
            )
        )
        for group in range(stage_groups):
            lines.append(
                f"        NGU_ACC4 stage{stage_index}Target{group} = "
                f"{_hlsl_acc4(layer[3][group * 4:group * 4 + 4])};"
            )
        source_groups = 0 if luma_input and stage_index == 0 else _groups(layer[0])
        for kernel_y in range(3):
            for kernel_x in range(3):
                tap = kernel_y * 3 + kernel_x
                tile_index = (
                    f"(stage{stage_index}Input.y + {kernel_y}) * "
                    f"{source_size} + stage{stage_index}Input.x + {kernel_x}"
                )
                if luma_input and stage_index == 0:
                    for output_group in range(stage_groups):
                        weights = (
                            _weight(layer, output_channel, 0, tap)
                            for output_channel in range(
                                output_group * 4,
                                output_group * 4 + 4,
                            )
                        )
                        lines.append(
                            f"        stage{stage_index}Target{output_group} = mad("
                            f"NGU_ACC({source_name}[{tile_index}]), "
                            f"{_hlsl_acc4(weights)}, "
                            f"stage{stage_index}Target{output_group});"
                        )
                    continue
                for input_group in range(source_groups):
                    for lane in range(4):
                        input_channel = input_group * 4 + lane
                        component = ("x", "y", "z", "w")[lane]
                        for output_group in range(stage_groups):
                            weights = (
                                _weight(
                                    layer,
                                    output_channel,
                                    input_channel,
                                    tap,
                                )
                                for output_channel in range(
                                    output_group * 4,
                                    output_group * 4 + 4,
                                )
                            )
                            lines.append(
                                f"        stage{stage_index}Target{output_group} = mad("
                                f"{source_name}[{input_group} * "
                                f"{source_size} * {source_size} + "
                                f"{tile_index}].{component}, "
                                f"{_hlsl_acc4(weights)}, "
                                f"stage{stage_index}Target{output_group});"
                            )
        for group in range(stage_groups):
            lines.extend(
                (
                    f"        stage{stage_index}Target{group} = max("
                    f"stage{stage_index}Target{group}, "
                    f"stage{stage_index}Target{group} * NGU_ACC(0.1f));",
                    f"        {stage_name}[{group} * "
                    f"{stage_size} * {stage_size} + "
                    f"stage{stage_index}Index] = "
                    f"stage{stage_index}Target{group};",
                )
            )
        lines.extend(
            (
                "    }",
                "    GroupMemoryBarrierWithGroupSync();",
                "",
            )
        )
    lines.extend(
        (
            "    int2 inputPixel = lrBlockStart + int2(Rmp8x8(tid));",
            "    if (inputPixel.x >= int(GetInputSize().x) || "
            "inputPixel.y >= int(GetInputSize().y)) {",
            "        return;",
            "    }",
        )
    )
    return declarations, lines, stage_names[-1]


def _emit_shared_residual_branch(
    layer: ShaderLayer,
    tile_name: str,
    phase_x: int,
    phase_y: int,
    *,
    indent: str,
) -> list[str]:
    lines = [
        f"{indent}residual = NGU_ACC({_hlsl_float(layer[3][0])});",
    ]
    for kernel_y, kernel_x in residual_kernel_taps(phase_x, phase_y):
        suffix = f"{kernel_y}{kernel_x}"
        lines.extend(
            (
                f"{indent}int2 headCoord{suffix} = NguClampInput(int2("
                f"(int(dest.x) + 1 - {kernel_x}) >> 1, "
                f"(int(dest.y) + 1 - {kernel_y}) >> 1));",
                f"{indent}int2 headLocal{suffix} = "
                f"headCoord{suffix} - lrBlockStart + int2(1, 1);",
            )
        )
        for group in range(_groups(layer[0])):
            lines.append(
                f"{indent}NGU_ACC4 headSample{suffix}_{group} = "
                f"{tile_name}[{group} * 10 * 10 + "
                f"headLocal{suffix}.y * 10 + headLocal{suffix}.x];"
            )
            for lane in range(4):
                input_channel = group * 4 + lane
                component = ("x", "y", "z", "w")[lane]
                lines.append(
                    f"{indent}residual = mad("
                    f"headSample{suffix}_{group}.{component}, "
                    f"NGU_ACC({_hlsl_float(_head_weight(layer, input_channel, kernel_y, kernel_x))}), "
                    f"residual);"
                )
    return lines


def _emit_shared_aa_correlation(
    weight_layer: ShaderLayer,
    bias: float,
    tile_name: str,
    variable: str,
    *,
    indent: str,
) -> list[str]:
    lines = [f"{indent}NGU_ACC {variable} = NGU_ACC({_hlsl_float(bias)});"]
    for kernel_y in range(3):
        for kernel_x in range(3):
            tap = kernel_y * 3 + kernel_x
            suffix = f"{kernel_y}{kernel_x}"
            lines.extend(
                (
                    f"{indent}int2 aaCoord{suffix} = NguClampInput("
                    f"inputPixel + int2({kernel_x - 1}, {kernel_y - 1}));",
                    f"{indent}int2 aaLocal{suffix} = "
                    f"aaCoord{suffix} - lrBlockStart + int2(1, 1);",
                )
            )
            for group in range(_groups(weight_layer[0])):
                sample = f"aaSample{suffix}_{group}"
                lines.append(
                    f"{indent}NGU_ACC4 {sample} = "
                    f"{tile_name}[{group} * 10 * 10 + "
                    f"aaLocal{suffix}.y * 10 + aaLocal{suffix}.x];"
                )
                for lane in range(4):
                    input_channel = group * 4 + lane
                    component = ("x", "y", "z", "w")[lane]
                    lines.append(
                        f"{indent}{variable} = mad("
                        f"{sample}.{component}, "
                        f"NGU_ACC({_hlsl_float(_weight(weight_layer, 0, input_channel, tap))}), "
                        f"{variable});"
                    )
    return lines


def _emit_output_color(*, indent: str) -> list[str]:
    return [
        f"{indent}float2 outputPos = (float2(dest) + 0.5f) * GetOutputPt();",
        f"{indent}float3 inputRgb = INPUT.SampleLevel("
        f"samLinear, outputPos, 0).rgb;",
        f"{indent}float2 originUv = mul(nguRgbToUv, inputRgb);",
        f"{indent}OUTPUT[dest] = MF4("
        f"mul(nguYuvToRgb, float3(newLuma, originUv)), 1.0f);",
    ]


def _emit_fused_residual_final_pass(
    index: int,
    inputs: tuple[str, ...],
    body_layers: list[ShaderLayer],
    head_layer: ShaderLayer,
) -> str:
    declarations, setup, final_tile_name = _emit_fused_feature_tile_setup(
        body_layers,
        inputs,
    )
    lines = [
        _pass_header(
            index,
            "NGU 2x fused body, residual and chroma",
            inputs,
            ("OUTPUT",),
            block_width=16,
            block_height=16,
        ),
        _input_luma_helper(),
        *declarations,
        f"void Pass{index}(uint2 blockStart, uint3 threadId) {{",
        *setup,
        "",
    ]
    for phase_x, phase_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        lines.extend(
            (
                "    {",
                f"        uint2 dest = uint2(inputPixel * 2 + "
                f"int2({phase_x}, {phase_y}));",
                "        float baseline = 0.0f;",
                "        NGU_ACC residual = NGU_ACC(0.0f);",
            )
        )
        lines.extend(
            _emit_baseline_branch(
                phase_x,
                phase_y,
                indent="        ",
            )
        )
        lines.extend(
            _emit_shared_residual_branch(
                head_layer,
                final_tile_name,
                phase_x,
                phase_y,
                indent="        ",
            )
        )
        lines.append("        float newLuma = baseline + float(residual);")
        lines.extend(_emit_output_color(indent="        "))
        lines.append("    }")
    lines.extend(("}", ""))
    return "\n".join(lines)


def _emit_fused_aa_final_pass(
    index: int,
    inputs: tuple[str, ...],
    body_layers: list[ShaderLayer],
    heads: list[ShaderLayer],
) -> str:
    east_source = aa_head_source(1, 0)
    south_source = aa_head_source(0, 1)
    diagonal_source = aa_head_source(1, 1)
    assert east_source is not None
    assert south_source is not None
    assert diagonal_source is not None
    declarations, setup, final_tile_name = _emit_fused_feature_tile_setup(
        body_layers,
        inputs,
    )
    lines = [
        _pass_header(
            index,
            "NGU 2x fused body, AA and chroma",
            inputs,
            ("OUTPUT",),
            block_width=16,
            block_height=16,
        ),
        _input_luma_helper(),
        *declarations,
        f"void Pass{index}(uint2 blockStart, uint3 threadId) {{",
        *setup,
        "    float origin = NguInputLuma(inputPixel);",
        "    float east = NguInputLuma(inputPixel + int2(1, 0));",
        "    float south = NguInputLuma(inputPixel + int2(0, 1));",
        "    float southeast = NguInputLuma(inputPixel + int2(1, 1));",
        "",
        "    {",
        "        uint2 dest = uint2(inputPixel * 2);",
        "        float newLuma = origin;",
    ]
    lines.extend(_emit_output_color(indent="        "))
    lines.extend(
        (
            "    }",
            "    {",
            "        uint2 dest = uint2(inputPixel * 2 + int2(1, 0));",
        )
    )
    east_weight, east_bias = east_source
    lines.extend(
        _emit_shared_aa_correlation(
            heads[east_weight],
            heads[east_bias][3][0],
            final_tile_name,
            "eastCorrection",
            indent="        ",
        )
    )
    lines.append(
        "        float newLuma = (origin + east) * 0.5f "
        "+ float(eastCorrection);"
    )
    lines.extend(_emit_output_color(indent="        "))
    lines.extend(
        (
            "    }",
            "    {",
            "        uint2 dest = uint2(inputPixel * 2 + int2(0, 1));",
        )
    )
    south_weight, south_bias = south_source
    lines.extend(
        _emit_shared_aa_correlation(
            heads[south_weight],
            heads[south_bias][3][0],
            final_tile_name,
            "southCorrection",
            indent="        ",
        )
    )
    lines.append(
        "        float newLuma = (origin + south) * 0.5f "
        "+ float(southCorrection);"
    )
    lines.extend(_emit_output_color(indent="        "))
    lines.extend(
        (
            "    }",
            "    {",
            "        uint2 dest = uint2(inputPixel * 2 + int2(1, 1));",
        )
    )
    diagonal_weight, diagonal_bias = diagonal_source
    lines.extend(
        _emit_shared_aa_correlation(
            heads[diagonal_weight],
            heads[diagonal_bias][3][0],
            final_tile_name,
            "diagonalCorrection",
            indent="        ",
        )
    )
    lines.append(
        "        float newLuma = (origin + east + south + southeast) "
        "* 0.25f + float(diagonalCorrection);"
    )
    lines.extend(_emit_output_color(indent="        "))
    lines.extend(("    }", "}", ""))
    return "\n".join(lines)


def render(
    model_id: str,
    layers: list[ShaderLayer],
    is_aa: bool,
    native_fp16: bool = False,
    shader_name: str | None = None,
) -> str:
    body, heads = _validate_layers(layers, is_aa)
    plan = build_plan(layers, is_aa)
    sections = [_emit_effect_header(plan, native_fp16)]
    for body_pass in plan.body:
        stages = body[
            body_pass.stage_index:body_pass.stage_index + body_pass.stage_count
        ]
        sections.append(
            _emit_single_body_pass(body_pass, stages[0])
            if body_pass.stage_count == 1
            else (
                _emit_fused_body_pass(body_pass, stages)
                if body_pass.stage_count == 2
                else _emit_triple_body_pass(body_pass, stages)
            )
        )
    final_index = plan.pass_count
    final_body_layers = [
        body[index]
        for index in plan.final_body_stages
    ]
    if final_body_layers and is_aa:
        sections.append(
            _emit_fused_aa_final_pass(
                final_index,
                plan.final_inputs,
                final_body_layers,
                heads,
            )
        )
    elif final_body_layers:
        sections.append(
            _emit_fused_residual_final_pass(
                final_index,
                plan.final_inputs,
                final_body_layers,
                heads[0],
            )
        )
    elif is_aa:
        sections.append(
            _emit_aa_final_pass(
                final_index,
                plan.final_inputs,
                heads,
            )
        )
    else:
        sections.append(
            _emit_residual_final_pass(
                final_index,
                plan.final_inputs,
                heads[0],
            )
        )
    return _crlf("\n\n".join(section.rstrip() for section in sections) + "\n\n")


def resolve_shader_stem(
    checkpoint: Path,
    model: NGU2x,
    override: str | None,
) -> str:
    if override is not None:
        stem = Path(override).name
        if stem != override or stem in ("", ".", ".."):
            raise ValueError("--shader-name 必须是不含目录的文件名前缀")
        return stem[:-5] if stem.lower().endswith(".hlsl") else stem
    if checkpoint.stem.startswith("NGU_ce_"):
        return checkpoint.stem
    return shader_stem_from_id(model.model_id)


def resolve_output_path(output: Path, shader_stem: str) -> Path:
    target = output.expanduser()
    if target.suffix.lower() == ".hlsl":
        return target
    return target / f"{shader_stem}.hlsl"


def write_effect(path: Path, content: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"拒绝覆盖已有 HLSL effect：{path}")
    payload = _crlf(content).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        delete=False,
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(payload)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="项目 PTH checkpoint 路径")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("magpie-effects"),
        help="HLSL 输出文件或目录；目录模式沿用 PTH 文件名",
    )
    parser.add_argument("--shader-name", help="覆盖输出文件名前缀与 pass 描述")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default="fp32",
        help="嵌入参数精度；默认保留 PTH 的 FP32 常量",
    )
    parser.add_argument(
        "--native-fp16",
        action="store_true",
        help="使用 MF 类型以允许 Magpie 开启原生 FP16 累计器",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖同名 HLSL 文件")
    args = parser.parse_args(argv)
    try:
        checkpoint = args.checkpoint.expanduser().resolve()
        model, layers = load_pth_layers(checkpoint, args.precision)
        stem = resolve_shader_stem(checkpoint, model, args.shader_name)
        destination = resolve_output_path(args.output, stem).resolve()
        hlsl = render(
            model.model_id,
            layers,
            model.is_aa,
            args.native_fp16,
            stem,
        )
        write_effect(destination, hlsl, overwrite=args.overwrite)
        plan = build_plan(layers, model.is_aa)
        report = {
            "checkpoint": str(checkpoint),
            "output": str(destination),
            "model": {
                "id": model.model_id,
                "mode": model.mode,
                "quality": model.quality,
                "option": model.option,
                "scale": model.scale,
                "is_aa": model.is_aa,
            },
            "precision": args.precision,
            "native_fp16": args.native_fp16,
            "pass_count": plan.pass_count,
            "feature_texture_count": len(plan.texture_names),
            "parameter_count": sum(
                len(weight) + len(bias)
                for _, _, weight, bias in layers
            ),
            "size_bytes": len(hlsl.encode("utf-8")),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
