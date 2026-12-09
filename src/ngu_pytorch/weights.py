"""校验并加载用户提取的 NGU FP32 参数档。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from .catalog import ModelSpec, ParameterSpec, StageSpec


class WeightArchiveError(ValueError):
    """FP32 档案缺失、损坏或结构无效时抛出。"""


@dataclass(frozen=True)
class LayerParameters:
    index: int
    in_channels: int
    out_channels: int
    kernel_size: int
    weight: torch.Tensor
    bias: torch.Tensor


@dataclass(frozen=True)
class LoadedModel:
    spec: ModelSpec
    body: tuple[LayerParameters, ...]
    heads: tuple[LayerParameters, ...]

    @property
    def is_aa(self) -> bool:
        return self.spec.is_aa


def _read_parameter(root: Path, parameter: ParameterSpec) -> torch.Tensor:
    path = root / parameter.path
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise WeightArchiveError(f"无法读取参数文件：{path}") from exc
    if len(data) != parameter.size:
        raise WeightArchiveError(
            f"参数大小不匹配：{path} "
            f"（预期 {parameter.size}，实际 {len(data)}）"
        )
    if hashlib.sha256(data).hexdigest() != parameter.sha256:
        raise WeightArchiveError(f"参数 SHA-256 不匹配：{path}")
    tensor = torch.frombuffer(bytearray(data), dtype=torch.float32).clone()
    if not torch.isfinite(tensor).all():
        raise WeightArchiveError(f"参数包含非有限值：{path}")
    return tensor


def _load_stage(root: Path, stage: StageSpec) -> LayerParameters:
    raw_weight = _read_parameter(root, stage.weights)
    raw_bias = _read_parameter(root, stage.bias)
    weight = raw_weight.reshape(
        stage.out_channels,
        stage.in_channels,
        stage.kernel_size,
        stage.kernel_size,
    )
    bias = raw_bias.reshape(stage.out_channels).div(255.0)
    return LayerParameters(
        index=stage.index,
        in_channels=stage.in_channels,
        out_channels=stage.out_channels,
        kernel_size=stage.kernel_size,
        weight=weight,
        bias=bias,
    )


def validate_archive_manifest(root: Path, model: ModelSpec) -> None:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WeightArchiveError(f"权重档 manifest 无效：{manifest_path}") from exc
    if (
        manifest.get("dtype") != "ieee754-binary32-le"
        or manifest.get("schema_version") != 1
        or model.id not in {entry.get("id") for entry in manifest.get("models", ())}
    ):
        raise WeightArchiveError(
            f"权重档 manifest 不包含 FP32 模型 {model.id}：{manifest_path}"
        )


def load_model_parameters(root: str | Path, spec: ModelSpec) -> LoadedModel:
    archive = Path(root).expanduser().resolve()
    if not archive.is_dir():
        raise WeightArchiveError(f"FP32 权重档不是目录：{archive}")
    validate_archive_manifest(archive, spec)
    loaded = tuple(_load_stage(archive, stage) for stage in spec.stages)
    head_count = 3 if spec.is_aa else 1
    if len(loaded) <= head_count:
        raise WeightArchiveError(f"{spec.id} 的原生 2× 计算图无效")
    body = loaded[:-head_count]
    heads = loaded[-head_count:]

    channels = 1
    for layer in body:
        if (
            layer.in_channels != channels
            or layer.out_channels == 1
            or layer.kernel_size != 3
        ):
            raise WeightArchiveError(f"{spec.id} 的 body stage 连接无效")
        channels = layer.out_channels
    if spec.is_aa:
        for head in heads:
            if (
                head.in_channels != channels
                or head.out_channels != 1
                or head.kernel_size != 3
            ):
                raise WeightArchiveError(f"{spec.id} 的 AA head 连接无效")
    else:
        head = heads[0]
        if (
            head.in_channels != channels
            or head.out_channels != 1
            or head.kernel_size != 4
        ):
            raise WeightArchiveError(f"{spec.id} 的残差 head 连接无效")
    return LoadedModel(spec=spec, body=body, heads=heads)

