from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from ngu_pytorch.catalog import load_catalog
from ngu_pytorch.model import NGU2x
from ngu_pytorch.weights import load_model_parameters


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "fp32"


pytestmark = pytest.mark.skipif(
    not (WEIGHTS / "manifest.json").is_file(),
    reason="私有 FP32 权重档尚未提取",
)


def _source() -> torch.Tensor:
    return torch.tensor(
        [-0.5, 0.0, 0.12345679, 0.75, 1.0, 1.5],
        dtype=torch.float32,
    ).reshape(1, 1, 2, 3)


def extracted_specs() -> list:
    manifest = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
    ids = {model["id"] for model in manifest["models"]}
    return [model for model in load_catalog().models if model.id in ids]


def test_extracted_manifest_matches_supported_scope() -> None:
    manifest = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
    specs = extracted_specs()
    assert manifest["dtype"] == "ieee754-binary32-le"
    assert manifest["quality"] in {"low", "medium", "high", "very_high", "all"}
    assert len(specs) == manifest["model_count"] == (
        72 if manifest["quality"] == "all" else 18
    )
    assert manifest["stage_count"] == sum(len(spec.stages) for spec in specs)
    assert manifest["parameter_files"] == sum(
        len(spec.stages) * 2 for spec in specs
    )
    assert manifest["parameter_bytes"] == sum(
        stage.weights.size + stage.bias.size
        for spec in specs
        for stage in spec.stages
    )
    if manifest["quality"] != "all":
        assert {spec.quality for spec in specs} == {manifest["quality"]}
    assert not list(WEIGHTS.rglob("*.f16le"))


def test_every_parameter_matches_catalog_hash() -> None:
    for spec in extracted_specs():
        for stage in spec.stages:
            for parameter in (stage.weights, stage.bias):
                data = (WEIGHTS / parameter.path).read_bytes()
                assert len(data) == parameter.size
                assert hashlib.sha256(data).hexdigest() == parameter.sha256


def test_all_extracted_models_run_and_match_strict_reference() -> None:
    source = _source()
    for spec in extracted_specs():
        model = NGU2x.from_model(WEIGHTS, spec).eval()
        with torch.no_grad():
            fast = model(source)
            strict = model.strict_forward(source)
        assert fast.shape == (1, 1, 4, 6)
        assert torch.isfinite(fast).all()
        torch.testing.assert_close(fast, strict, rtol=2e-6, atol=2e-6)
        if spec.is_aa:
            torch.testing.assert_close(
                fast[:, :, 0::2, 0::2],
                source,
                rtol=0,
                atol=0,
            )


def test_all_extracted_models_match_cpu_goldens() -> None:
    fixture_path = ROOT / "tests" / "golden_all_fp32_cpu.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    peak = float((1 << fixture["bits"]) - 1)
    source = torch.tensor(fixture["input_u16"], dtype=torch.float32).reshape(
        1, 1, fixture["height"], fixture["width"]
    ) / peak
    specs = extracted_specs()
    catalog = load_catalog()
    assert len(fixture["models"]) == fixture["model_count"] == 72
    assert set(fixture["models"]) == {model.id for model in catalog.models}
    assert {spec.id for spec in specs} <= set(fixture["models"])
    for spec in specs:
        assert fixture["models"][spec.id]["strict_bitwise"] is True
        expected_bits = torch.tensor(
            fixture["models"][spec.id]["output_u32le"],
            dtype=torch.uint32,
        ).reshape(1, 1, fixture["height"] * 2, fixture["width"] * 2)
        expected = expected_bits.view(torch.float32)
        model = NGU2x.from_model(WEIGHTS, spec).eval()
        with torch.no_grad():
            strict = model.strict_forward(source)
            fast = model(source)
        assert torch.equal(
            strict.contiguous().view(torch.uint32),
            expected.contiguous().view(torch.uint32),
        )
        torch.testing.assert_close(fast, expected, rtol=1e-6, atol=8e-7)


def test_body_and_head_shapes_follow_audited_catalog() -> None:
    catalog = load_catalog()
    aa = load_model_parameters(
        WEIGHTS,
        catalog.select("aa", "very_high", 14),
    )
    sharp = load_model_parameters(
        WEIGHTS,
        catalog.select("sharp", "very_high", 14),
    )
    assert len(aa.heads) == 3
    assert all(head.kernel_size == 3 and head.out_channels == 1 for head in aa.heads)
    assert len(sharp.heads) == 1
    assert sharp.heads[0].kernel_size == 4


def test_model_rejects_invalid_input() -> None:
    model = NGU2x.from_weights(
        WEIGHTS,
        mode="sharp",
        quality="very_high",
        option=0,
    ).eval()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 2, 3, 4))
    with pytest.raises(ValueError):
        model(torch.tensor([[[[float("nan")]]]]))
    with pytest.raises(TypeError):
        model(torch.zeros(1, 1, 3, 4, dtype=torch.float64))

