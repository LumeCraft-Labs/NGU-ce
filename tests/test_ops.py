from __future__ import annotations

import torch
import pytest

from ngu_pytorch.ops import (
    aa_combine,
    baseline_pass,
    correlate,
    packed_residual,
    residual_combine,
)


def test_correlation_replicates_edges_and_uses_point_one_slope() -> None:
    source = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 1, 1, 3)
    weight = torch.zeros((1, 1, 3, 3))
    weight[0, 0, 1, 0] = -1.0
    hidden = correlate(source, weight, torch.zeros(1))
    linear = correlate(source, weight, torch.zeros(1), activate=False)
    torch.testing.assert_close(hidden[:, :, :, 1:], torch.tensor([-.1, -.2]).reshape(1, 1, 1, 2))
    torch.testing.assert_close(
        linear[:, :, :, 2:3],
        torch.tensor([-2.0]).reshape(1, 1, 1, 1),
    )


def test_baseline_matches_audited_coefficients_and_extends_range() -> None:
    source = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]).reshape(1, 1, 1, 5)
    result = baseline_pass(source, horizontal=True)
    assert result[0, 0, 0, 0].item() == pytest.approx(-0.02109375, abs=1e-7)
    assert result[0, 0, 0, 1].item() == pytest.approx(0.04609375, abs=1e-7)
    assert result.min().item() < 0.0
    assert result.max().item() > 1.0

def test_aa_combine_preserves_native_phase_and_packed_head_order() -> None:
    source = torch.tensor([0.5]).reshape(1, 1, 1, 1)
    heads = torch.tensor([1.5, 2.125, 4.125, 0.0]).reshape(1, 4, 1, 1)
    result = aa_combine(source, heads)
    torch.testing.assert_close(
        result,
        torch.tensor([0.5, 2.625, 2.0, 4.625]).reshape(1, 1, 2, 2),
        rtol=0,
        atol=0,
    )
    reduced = aa_combine(source, heads[:, :3])
    assert torch.equal(
        reduced.contiguous().view(torch.uint32),
        result.contiguous().view(torch.uint32),
    )


def test_packed_residual_matches_independent_stride_two_formula() -> None:
    torch.manual_seed(7)
    for width, height in ((1, 1), (1, 5), (5, 1), (5, 3), (6, 4)):
        features = torch.randint(-30, 71, (1, 8, height, width)).float() / 100.0
        weight = torch.randint(-40, 39, (1, 8, 4, 4)).float() / 127.0
        bias = torch.tensor([31.0 / 255.0])
        packed = packed_residual(features, weight, bias)
        output = residual_combine(
            packed,
            torch.zeros((1, 1, height * 2, width * 2)),
        )
        for y in range(height * 2):
            for x in range(width * 2):
                expected = bias[0].item()
                for channel in range(8):
                    for ky in range((y + 1) % 2, 4, 2):
                        for kx in range((x + 1) % 2, 4, 2):
                            input_y = min(max((y + 1 - ky) // 2, 0), height - 1)
                            input_x = min(max((x + 1 - kx) // 2, 0), width - 1)
                            expected += (
                                features[0, channel, input_y, input_x].item()
                                * weight[0, channel, ky, kx].item()
                            )
                assert abs(output[0, 0, y, x].item() - expected) <= 3e-5

