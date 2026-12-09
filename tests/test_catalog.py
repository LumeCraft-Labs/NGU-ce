from __future__ import annotations

import pytest

from ngu_pytorch.catalog import CatalogError, load_catalog


def test_catalog_covers_native_2x_models() -> None:
    catalog = load_catalog()
    assert len(catalog.models) == 72
    assert all(model.scale == 2 for model in catalog.models)
    assert all(not stage.expand_2x for model in catalog.models for stage in model.stages)


def test_very_high_selection_covers_all_required_models() -> None:
    catalog = load_catalog()
    selected = catalog.quality_models("very_high")
    assert len(selected) == 18
    assert [model.id for model in selected[:3]] == [
        "aa_2x_very_high",
        "soft_2x_very_high",
        "standard_2x_very_high",
    ]
    assert sum(model.mode == "sharp" for model in selected) == 15
    assert {model.option for model in selected if model.mode == "sharp"} == set(range(15))


def test_each_quality_covers_all_18_variants() -> None:
    catalog = load_catalog()
    for quality in ("low", "medium", "high", "very_high"):
        selected = catalog.quality_models(quality)
        assert len(selected) == 18
        assert sum(model.mode == "sharp" for model in selected) == 15
        assert {model.option for model in selected if model.mode == "sharp"} == set(
            range(15)
        )


def test_non_sharp_options_alias_zero() -> None:
    catalog = load_catalog()
    for mode in ("aa", "soft", "standard"):
        assert catalog.select(mode, "very_high", 0) is catalog.select(
            mode, "very_high", 14
        )
    assert catalog.select("sharp", "very_high", 14).option == 14


@pytest.mark.parametrize("mode,quality,option", [
    ("invalid", "very_high", 0),
    ("sharp", "invalid", 0),
    ("sharp", "very_high", -1),
    ("sharp", "very_high", 15),
])
def test_invalid_selection_is_rejected(mode: str, quality: str, option: int) -> None:
    with pytest.raises(CatalogError):
        load_catalog().select(mode, quality, option)

