#!/usr/bin/env python3
"""从 madVR64.ax 0.92.17 提取已审计的 NGU 2× FP32 参数。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "models" / "madvr09217-index.json"
SOURCE_SIZE = 10_645_576
SOURCE_SHA256 = "9f684ba984344d5f578e1590d7d0a62b6b93386598fdfee6b5ae0aa560bf7164"
INDEX_SHA256 = "da7412175e69448e0f94fa1c1836c8ad4e154365d91934171daf09cdfb835ac6"
FAMILY_MODES = {28: "aa", 32: "soft", 36: "standard", 40: "sharp"}
QUALITIES = ("low", "medium", "high", "very_high")


class FormatError(ValueError):
    """输入不符合已审计的 madVR 或索引格式时抛出。"""


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def take(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset > len(self.data) - size:
            raise FormatError(f"读取越界：{offset:#x}+{size:#x}")
        return self.data[offset : offset + size]

    def unpack(self, fmt: str, offset: int) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(offset, size))

    def u32(self, offset: int) -> int:
        return self.unpack("<I", offset)[0]


class PE:
    """用于参数 RVA 的最小只读 PE section 映射器。"""

    def __init__(self, data: bytes) -> None:
        reader = Reader(data)
        if reader.take(0, 2) != b"MZ":
            raise FormatError("不是 PE 文件：缺少 MZ 签名")
        pe = reader.u32(0x3C)
        if reader.take(pe, 4) != b"PE\0\0":
            raise FormatError("缺少 PE 签名")
        section_count = reader.unpack("<H", pe + 6)[0]
        optional_size = reader.unpack("<H", pe + 20)[0]
        optional = pe + 24
        magic = reader.unpack("<H", optional)[0]
        if magic not in (0x10B, 0x20B):
            raise FormatError("不支持的 PE optional header")
        self.headers_size = reader.u32(optional + 60)
        self._reader = reader
        self._sections: list[tuple[int, int, int]] = []
        for index in range(section_count):
            section = optional + optional_size + index * 40
            virtual_size, virtual_address, raw_size, raw_offset = reader.unpack(
                "<IIII", section + 8
            )
            reader.take(section, 40)
            reader.take(raw_offset, raw_size)
            self._sections.append((virtual_address, raw_size, raw_offset))
            if virtual_size < 0:
                raise FormatError("PE section 长度无效")

    def take_rva(self, rva: int, size: int) -> bytes:
        if rva < 0 or size < 0:
            raise FormatError("RVA 或参数长度为负数")
        if rva < self.headers_size and size <= self.headers_size - rva:
            return self._reader.take(rva, size)
        matches: list[int] = []
        for virtual_address, raw_size, raw_offset in self._sections:
            delta = rva - virtual_address
            if 0 <= delta < raw_size and size <= raw_size - delta:
                matches.append(raw_offset + delta)
        if len(matches) != 1:
            raise FormatError(f"RVA 未映射或存在歧义：{rva:#x}")
        return self._reader.take(matches[0], size)


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_catalog(path: Path = INDEX_PATH) -> dict[str, Any]:
    raw = path.read_bytes()
    if digest(raw) != INDEX_SHA256:
        raise FormatError("模型索引与已审计的 schema-3 SHA-256 不匹配")
    try:
        catalog = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormatError(f"模型索引 JSON 无效：{exc}") from exc
    if catalog.get("schema_version") != 3:
        raise FormatError("不支持的模型索引 schema")
    return catalog


def select_models(
    catalog: dict[str, Any],
    quality: str,
    model_ids: tuple[str, ...],
) -> list[dict[str, Any]]:
    quality_ids = {
        name: index for index, name in enumerate(QUALITIES)
    }
    models = catalog.get("models")
    if not isinstance(models, list):
        raise FormatError("模型索引缺少 models 数组")
    selected: list[dict[str, Any]] = []
    wanted_ids = set(model_ids)
    for model in models:
        family = model.get("family_id")
        matches_quality = quality == "all" or model.get("quality") == quality_ids.get(quality)
        if (
            model.get("selector_id") == 0
            and family in FAMILY_MODES
            and model.get("scale") == 2
            and matches_quality
            and (not wanted_ids or model.get("id") in wanted_ids)
        ):
            selected.append(model)
    if wanted_ids:
        missing = wanted_ids - {model["id"] for model in selected}
        if missing:
            raise FormatError("未知或超出范围的模型 id：" + ", ".join(sorted(missing)))
    expected = 72 if quality == "all" else 18
    if wanted_ids:
        expected = len(wanted_ids)
    if len(selected) != expected:
        raise FormatError(f"模型选择不完整：预期 {expected} 个，实际 {len(selected)} 个")
    return selected


def validate_stage(model: dict[str, Any], stage: dict[str, Any]) -> None:
    ci = stage.get("in_channels")
    co = stage.get("out_channels")
    kernel = stage.get("kernel_size")
    if (
        not isinstance(ci, int)
        or not isinstance(co, int)
        or not isinstance(kernel, int)
        or ci not in (1, 8, 12, 16)
        or co not in (1, 8, 12, 16)
        or kernel not in (3, 4)
    ):
        raise FormatError(f"{model.get('id')} 的 stage 形状无效")
    for kind, count in (("weights", ci * co * kernel * kernel), ("bias", co)):
        blob = stage.get(kind)
        if not isinstance(blob, dict):
            raise FormatError(f"{model.get('id')} 缺少 {kind} 元数据")
        if blob.get("size") != count * 4:
            raise FormatError(f"{model.get('id')} 的 {kind} 长度无效")
        if len(blob.get("sha256", "")) != 64:
            raise FormatError(f"{model.get('id')} 的 {kind} SHA-256 无效")


def parameter_bytes(pe: PE, model: dict[str, Any], stage: dict[str, Any], kind: str) -> bytes:
    blob = stage[kind]
    raw = pe.take_rva(blob["rva"], blob["size"])
    if digest(raw) != blob["sha256"]:
        raise FormatError(
            f"参数 SHA-256 不匹配：{model['id']}/stage{stage['index']:02d}.{kind}"
        )
    if not all(math.isfinite(value[0]) for value in struct.iter_unpack("<f", raw)):
        raise FormatError(
            f"参数包含非有限值：{model['id']}/stage{stage['index']:02d}.{kind}"
        )
    return raw


def extract(
    source: Path,
    output: Path,
    quality: str = "very_high",
    model_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    source = source.resolve()
    raw = source.read_bytes()
    if len(raw) != SOURCE_SIZE or digest(raw) != SOURCE_SHA256:
        raise FormatError("输入文件不受支持：必须是 SHA-256 精确匹配的 madVR64.ax 0.92.17")
    catalog = load_catalog()
    models = select_models(catalog, quality, model_ids)
    pe = PE(raw)

    files: dict[Path, bytes] = {}
    exported_models: list[dict[str, Any]] = []
    for model in models:
        stages = model.get("stages")
        if not isinstance(stages, list):
            raise FormatError(f"模型缺少 stages：{model.get('id')}")
        exported_stages: list[dict[str, Any]] = []
        for stage in stages:
            validate_stage(model, stage)
            stage_index = stage.get("index")
            if stage_index != len(exported_stages):
                raise FormatError(f"{model['id']} 的 stage 索引不连续")
            exported = {
                "index": stage_index,
                "in_channels": stage["in_channels"],
                "out_channels": stage["out_channels"],
                "kernel_size": stage["kernel_size"],
            }
            for kind in ("weights", "bias"):
                relative = (
                    Path(model["id"])
                    / f"stage{stage_index:02d}.{kind}.f32le"
                )
                files[relative] = parameter_bytes(pe, model, stage, kind)
                exported[kind] = {
                    "path": relative.as_posix(),
                    "size": len(files[relative]),
                    "sha256": digest(files[relative]),
                }
            exported_stages.append(exported)
        exported_models.append(
            {
                "id": model["id"],
                "mode": FAMILY_MODES[model["family_id"]],
                "quality": QUALITIES[model["quality"]],
                "selector_option": model["selector_option"],
                "stages": exported_stages,
            }
        )

    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FormatError(f"输出必须是尚不存在或空的目录：{output}")
    output.mkdir(parents=True, exist_ok=True)
    for relative, data in files.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            file.write(data)
    manifest = {
        "schema_version": 1,
        "dtype": "ieee754-binary32-le",
        "source_sha256": SOURCE_SHA256,
        "index_sha256": INDEX_SHA256,
        "bias_transform": "模型加载时执行 FP32 raw/255",
        "quality": quality,
        "model_count": len(exported_models),
        "stage_count": sum(len(model["stages"]) for model in exported_models),
        "parameter_files": len(files),
        "parameter_bytes": sum(len(data) for data in files.values()),
        "models": exported_models,
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="精确匹配 madVR64.ax 0.92.17 的路径")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "weights" / "fp32",
        help="新建输出权重档目录（默认：<project>/weights/fp32）",
    )
    parser.add_argument(
        "--quality",
        choices=(*QUALITIES, "all"),
        default="very_high",
        help="提取单个质量档（18 个模型）或全部原生 2× 质量档（72 个模型）",
    )
    parser.add_argument(
        "--model-id",
        action="append",
        default=[],
        help="只提取明确指定的已审计原生 2× 模型 id，可重复",
    )
    args = parser.parse_args(argv)
    try:
        manifest = extract(
            args.source,
            args.output,
            quality=args.quality,
            model_ids=tuple(args.model_id),
        )
    except (OSError, FormatError, KeyError, TypeError, struct.error) as exc:
        print(f"提取失败：{exc}", file=sys.stderr)
        return 1
    print(
        f"已将 {manifest['model_count']} 个模型 / "
        f"{manifest['parameter_files']} 个 FP32 文件提取到 {args.output.resolve()}"
    )
    print(manifest["parameter_bytes"], "参数字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
