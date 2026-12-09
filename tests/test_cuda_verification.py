from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
VERIFY_CUDA = runpy.run_path(ROOT / "tests" / "verify_cuda.py")


def test_cuda_documentation_covers_verifier() -> None:
    documentation = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (
            ROOT / "README.md",
            ROOT / "用户手册.md",
            ROOT / "docs" / "development.md",
        )
    )
    assert "tests/verify_cuda.py" in documentation
    assert "--quality" in documentation
    assert "--precision both" in documentation
    assert "--require-cuda" in documentation


def test_cuda_verifier_forces_full_fp32_precision() -> None:
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")

        VERIFY_CUDA["configure_full_fp32_precision"]()

        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.set_float32_matmul_precision(previous_matmul_precision)


@pytest.mark.skipif(torch.cuda.is_available(), reason="此测试需要在无 CUDA 的参考机器运行")
def test_cuda_verifier_reports_an_explicit_skip(tmp_path: Path) -> None:
    report = tmp_path / "cuda-report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "verify_cuda.py"),
            "--report",
            str(report),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["status"] == "skipped_no_cuda"
    assert document["models"] == []
    assert document["selection"]["quality"] == "all"
    assert document["selection"]["model_count"] == 72
    assert document["selection"]["quality_counts"] == {
        "low": 18,
        "medium": 18,
        "high": 18,
        "very_high": 18,
    }
    assert len(document["selection"]["model_ids"]) == 72
    assert document["selection"]["mode_counts"] == {
        "aa": 4,
        "sharp": 60,
        "soft": 4,
        "standard": 4,
    }
    assert document["tolerances"]["fp32"] == {"atol": 2e-5, "rtol": 2e-5}
    assert document["tolerances"]["fp16"] == {"atol": 3e-3, "rtol": 3e-3}


@pytest.mark.skipif(torch.cuda.is_available(), reason="此测试需要在无 CUDA 的参考机器运行")
@pytest.mark.parametrize("quality", ["low", "medium", "high", "very_high"])
def test_cuda_verifier_can_select_one_quality(
    tmp_path: Path,
    quality: str,
) -> None:
    report = tmp_path / f"{quality}.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "verify_cuda.py"),
            "--quality",
            quality,
            "--report",
            str(report),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["status"] == "skipped_no_cuda"
    assert document["selection"]["quality"] == quality
    assert document["selection"]["model_count"] == 18
    assert len(document["selection"]["model_ids"]) == 18
    assert document["selection"]["quality_counts"][quality] == 18
