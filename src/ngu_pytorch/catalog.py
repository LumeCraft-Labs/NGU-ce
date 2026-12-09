"""加载和选择已审计的 NGU 模型目录。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any


INDEX_SHA256 = "da7412175e69448e0f94fa1c1836c8ad4e154365d91934171daf09cdfb835ac6"
FAMILY_MODES = {28: "aa", 32: "soft", 36: "standard", 40: "sharp"}
QUALITIES = ("low", "medium", "high", "very_high")
MODES = ("aa", "soft", "standard", "sharp")


class CatalogError(ValueError):
    """内置 NGU 模型目录或模型选择无效时抛出。"""


@dataclass(frozen=True)
class ParameterSpec:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class StageSpec:
    index: int
    in_channels: int
    out_channels: int
    kernel_size: int
    expand_2x: bool
    weights: ParameterSpec
    bias: ParameterSpec


@dataclass(frozen=True)
class ModelSpec:
    id: str
    mode: str
    quality: str
    option: int
    scale: int
    stages: tuple[StageSpec, ...]

    @property
    def is_aa(self) -> bool:
        return self.mode == "aa"


@dataclass(frozen=True)
class Catalog:
    source_sha256: str
    index_sha256: str
    models: tuple[ModelSpec, ...]

    @lru_cache(maxsize=None)
    def by_id(self, model_id: str) -> ModelSpec:
        for model in self.models:
            if model.id == model_id:
                return model
        raise CatalogError(f"未知的原生 2× 模型 id：{model_id}")

    def select(self, mode: str, quality: str, option: int = 0) -> ModelSpec:
        if mode not in MODES:
            raise CatalogError(f"mode 必须是以下值之一：{', '.join(MODES)}")
        if quality not in QUALITIES:
            raise CatalogError(f"quality 必须是以下值之一：{', '.join(QUALITIES)}")
        if not isinstance(option, int) or isinstance(option, bool) or not 0 <= option <= 14:
            raise CatalogError("option 必须是 0..14 范围内的整数")
        if mode != "sharp":
            option = 0
        suffix = "" if option == 0 else f"_option{option:02d}"
        return self.by_id(f"{mode}_2x_{quality}{suffix}")

    def quality_models(self, quality: str) -> tuple[ModelSpec, ...]:
        if quality not in QUALITIES:
            raise CatalogError(f"quality 必须是以下值之一：{', '.join(QUALITIES)}")
        return tuple(model for model in self.models if model.quality == quality)


def packaged_index_path() -> Path:
    return Path(str(resources.files("ngu_pytorch").joinpath("data/madvr09217-index.json")))


def _parameter_spec(model_id: str, stage: dict[str, Any], kind: str) -> ParameterSpec:
    blob = stage.get(kind)
    if not isinstance(blob, dict):
        raise CatalogError(f"{model_id}：缺少 {kind} 元数据")
    size = blob.get("size")
    sha256 = blob.get("sha256")
    if not isinstance(size, int) or size <= 0:
        raise CatalogError(f"{model_id}：{kind} 大小无效")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise CatalogError(f"{model_id}：{kind} SHA-256 无效")
    return ParameterSpec(
        path=f"{model_id}/stage{stage['index']:02d}.{kind}.f32le",
        size=size,
        sha256=sha256,
    )


def _stage_spec(model_id: str, stage: dict[str, Any], expected_index: int) -> StageSpec:
    index = stage.get("index")
    ci = stage.get("in_channels")
    co = stage.get("out_channels")
    kernel = stage.get("kernel_size")
    expand = stage.get("expand_2x")
    if index != expected_index:
        raise CatalogError(f"{model_id}：stage 索引不连续")
    if (
        not isinstance(ci, int)
        or not isinstance(co, int)
        or not isinstance(kernel, int)
        or ci not in (1, 8, 12, 16)
        or co not in (1, 8, 12, 16)
        or kernel not in (3, 4)
        or not isinstance(expand, bool)
        or expand
    ):
        raise CatalogError(f"{model_id}：原生 2× stage 形状无效")
    for kind, count in (("weights", ci * co * kernel * kernel), ("bias", co)):
        blob = stage.get(kind)
        if not isinstance(blob, dict) or blob.get("size") != count * 4:
            raise CatalogError(f"{model_id}：stage {index} 的 {kind} 长度无效")
    return StageSpec(
        index=index,
        in_channels=ci,
        out_channels=co,
        kernel_size=kernel,
        expand_2x=expand,
        weights=_parameter_spec(model_id, stage, "weights"),
        bias=_parameter_spec(model_id, stage, "bias"),
    )


def _model_spec(raw: dict[str, Any]) -> ModelSpec:
    family = raw.get("family_id")
    scale = raw.get("scale")
    quality = raw.get("quality")
    option = raw.get("selector_option")
    model_id = raw.get("id")
    if (
        raw.get("selector_id") != 0
        or family not in FAMILY_MODES
        or scale != 2
        or not isinstance(quality, int)
        or not 0 <= quality < len(QUALITIES)
        or not isinstance(option, int)
        or not 0 <= option <= 14
        or not isinstance(model_id, str)
    ):
        raise CatalogError("原生 2× 模型元数据无效")
    raw_stages = raw.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise CatalogError(f"{model_id}：缺少 stages")
    stages = tuple(
        _stage_spec(model_id, stage, index)
        for index, stage in enumerate(raw_stages)
    )
    expected_id = f"{FAMILY_MODES[family]}_2x_{QUALITIES[quality]}"
    if option:
        expected_id += f"_option{option:02d}"
    if model_id != expected_id:
        raise CatalogError(f"模型 id 不匹配：预期 {expected_id}，实际 {model_id}")
    return ModelSpec(
        id=model_id,
        mode=FAMILY_MODES[family],
        quality=QUALITIES[quality],
        option=option,
        scale=scale,
        stages=stages,
    )


@lru_cache(maxsize=1)
def load_catalog(index_path: Path | None = None) -> Catalog:
    path = index_path or packaged_index_path()
    raw_bytes = path.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest()
    if actual != INDEX_SHA256:
        raise CatalogError("模型索引与已审计的 schema-3 SHA-256 不匹配")
    try:
        raw = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"模型索引 JSON 无效：{exc}") from exc
    if (
        raw.get("schema_version") != 3
        or raw.get("source_sha256")
        != "9f684ba984344d5f578e1590d7d0a62b6b93386598fdfee6b5ae0aa560bf7164"
    ):
        raise CatalogError("不支持的模型索引来源或 schema")
    selected = tuple(
        _model_spec(model)
        for model in raw.get("models", ())
        if model.get("selector_id") == 0 and model.get("scale") == 2
    )
    if len(selected) != 72 or len({model.id for model in selected}) != 72:
        raise CatalogError("已审计目录必须恰好包含 72 个原生 2× 模型")
    return Catalog(
        source_sha256=raw["source_sha256"],
        index_sha256=actual,
        models=selected,
    )


def select_model(mode: str, quality: str, option: int = 0) -> ModelSpec:
    return load_catalog().select(mode, quality, option)

