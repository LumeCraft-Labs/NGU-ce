from __future__ import annotations

from pathlib import Path
import runpy

import pytest
import torch

from ngu_pytorch.catalog import select_model
from ngu_pytorch.checkpoint import load_checkpoint, save_checkpoint
from ngu_pytorch.model import NGU2x
from ngu_pytorch.training import clone_trainable_student
from ngu_pytorch.weights import LayerParameters, LoadedModel


ROOT = Path(__file__).resolve().parents[1]
DISTILL = runpy.run_path(ROOT / "tools" / "distill_pth.py")


def synthetic_model() -> NGU2x:
    spec = select_model("sharp", "very_high", 0)
    layers = tuple(
        LayerParameters(
            index=stage.index,
            in_channels=stage.in_channels,
            out_channels=stage.out_channels,
            kernel_size=stage.kernel_size,
            weight=torch.full(
                (
                    stage.out_channels,
                    stage.in_channels,
                    stage.kernel_size,
                    stage.kernel_size,
                ),
                0.01,
            ),
            bias=torch.zeros(stage.out_channels),
        )
        for stage in spec.stages
    )
    return NGU2x(LoadedModel(spec, layers[:-1], layers[-1:])).eval()


def test_clone_trainable_student_randomizes_only_learned_state() -> None:
    teacher = synthetic_model()
    original = {
        name: value.clone()
        for name, value in teacher.state_dict().items()
    }

    student = clone_trainable_student(teacher, seed=7)

    assert not tuple(teacher.parameters())
    assert len(tuple(student.parameters())) == len(teacher.state_dict())
    assert all(parameter.requires_grad for parameter in student.parameters())
    assert any(
        not torch.equal(original[name], value)
        for name, value in student.state_dict().items()
    )
    assert all(
        torch.equal(original[name], value)
        for name, value in teacher.state_dict().items()
    )


def test_trainable_student_gradients_and_checkpoint_round_trip(
    tmp_path: Path,
) -> None:
    student = clone_trainable_student(synthetic_model(), seed=11)
    source = torch.randn(1, 1, 8, 10)
    student(source).square().mean().backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in student.parameters()
    )
    output = save_checkpoint(student, tmp_path / "student.pth")
    restored = load_checkpoint(output)
    assert not tuple(restored.parameters())
    for name, expected in student.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected)


def test_distillation_sampler_uses_every_path_before_repeating() -> None:
    paths = [Path(f"{index}.png") for index in range(7)]
    sampler = DISTILL["ShuffledPathSampler"](paths, seed=3)

    first_epoch = sampler.sample(len(paths))
    second_epoch = sampler.sample(3)

    assert set(first_epoch) == set(paths)
    assert len(first_epoch) == len(set(first_epoch))
    assert len(second_epoch) == len(set(second_epoch))
    assert sampler.used_paths == set(paths)
    assert sampler.completed_epochs == 1


def test_distillation_defaults_to_every_image() -> None:
    parser = DISTILL["build_parser"]()
    args = parser.parse_args(
        ["teacher.pth", "--dataset", "training-images"]
    )

    assert args.max_images == 0


@pytest.mark.parametrize(
    ("requested_steps", "image_count", "batch_size", "expected"),
    (
        (100, 37, 8, 100),
        (300, 37, 16, 300),
        (2, 7, 2, 4),
        (3, 5, 2, 3),
        (1, 1, 8, 1),
    ),
)
def test_distillation_steps_cover_every_selected_image(
    requested_steps: int,
    image_count: int,
    batch_size: int,
    expected: int,
) -> None:
    resolve_training_steps = DISTILL["resolve_training_steps"]

    assert resolve_training_steps(
        requested_steps,
        image_count,
        batch_size,
    ) == expected
