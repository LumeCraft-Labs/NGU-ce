"""为 NGU ONNX 转换提供带元数据的安全 PTH checkpoint。"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .catalog import select_model
from .weights import LayerParameters, LoadedModel

if TYPE_CHECKING:
    from .model import NGU2x


CHECKPOINT_FORMAT = "ngu-pytorch-state-dict"
CHECKPOINT_VERSION = 1
MODE_FILE_LABELS = {
    "aa": "AA",
    "sharp": "Sharp",
    "soft": "Soft",
    "standard": "Std",
}
QUALITY_FILE_LABELS = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "very_high": "vhigh",
}


class CheckpointError(ValueError):
    """PTH 不是本工程支持的 checkpoint 时抛出。"""


def checkpoint_filename(
    mode: str,
    quality: str,
    option: int = 0,
    scale: int = 2,
    *,
    include_option: bool | None = None,
) -> str:
    """按 NGU_ce 命名规则生成 PTH 文件名。"""
    try:
        mode_label = MODE_FILE_LABELS[mode]
        quality_label = QUALITY_FILE_LABELS[quality]
    except KeyError as exc:
        raise CheckpointError(f"无法生成文件名：不支持 mode/quality {mode}/{quality}") from exc
    if not isinstance(option, int) or isinstance(option, bool) or not 0 <= option <= 14:
        raise CheckpointError("无法生成文件名：option 必须是 0..14 内的整数")
    if scale != 2:
        raise CheckpointError("无法生成文件名：当前仅支持 2× 模型")
    if include_option is None:
        include_option = mode == "sharp" and option != 0
    option_label = f"_opt{option}" if mode == "sharp" and include_option else ""
    return f"NGU_ce_{mode_label}{option_label}_{quality_label}_x{scale}.pth"


def save_checkpoint(model: "NGU2x", output: str | Path) -> Path:
    path = Path(output).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已有 checkpoint：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().to("cpu", copy=True)
        for name, tensor in model.state_dict().items()
    }
    if any(tensor.dtype != torch.float32 for tensor in state_dict.values()):
        raise CheckpointError("参考 checkpoint 要求模型 buffer 为 FP32")
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model": {
            "id": model.model_id,
            "mode": model.mode,
            "quality": model.quality,
            "option": model.option,
            "scale": model.scale,
            "is_aa": model.is_aa,
            "reference_precision": "fp32",
        },
        "state_dict": state_dict,
    }
    torch.save(payload, path)
    return path


def _metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = payload.get("model")
    if not isinstance(metadata, dict):
        raise CheckpointError("checkpoint 缺少模型元数据")
    required = ("id", "mode", "quality", "option", "scale", "is_aa")
    if any(key not in metadata for key in required):
        raise CheckpointError("checkpoint 模型元数据不完整")
    if (
        not isinstance(metadata["id"], str)
        or not isinstance(metadata["mode"], str)
        or not isinstance(metadata["quality"], str)
        or not isinstance(metadata["option"], int)
        or metadata["scale"] != 2
        or not isinstance(metadata["is_aa"], bool)
        or metadata.get("reference_precision") != "fp32"
    ):
        raise CheckpointError("checkpoint 模型元数据无效")
    return metadata


def _tensor(state: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    value = state.get(name)
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
        raise CheckpointError(f"checkpoint 张量缺失或不是 FP32：{name}")
    return value.detach().clone()


def load_checkpoint(path: str | Path) -> "NGU2x":
    from .model import NGU2x

    checkpoint = Path(path).expanduser().resolve()
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise CheckpointError(f"无法加载项目 checkpoint：{checkpoint}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("format") != CHECKPOINT_FORMAT
        or payload.get("version") != CHECKPOINT_VERSION
    ):
        raise CheckpointError("不支持的 PTH checkpoint 格式")
    metadata = _metadata(payload)
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise CheckpointError("checkpoint state_dict 无效")
    try:
        spec = select_model(
            metadata["mode"],
            metadata["quality"],
            metadata["option"],
        )
    except ValueError as exc:
        raise CheckpointError("checkpoint 选择的模型未经过审计") from exc
    if spec.id != metadata["id"] or spec.is_aa != metadata["is_aa"]:
        raise CheckpointError("checkpoint 元数据与模型目录不匹配")

    body_count = len(spec.stages) - (3 if spec.is_aa else 1)
    body: list[LayerParameters] = []
    for index in range(body_count):
        stage = spec.stages[index]
        body.append(
            LayerParameters(
                index=index,
                in_channels=stage.in_channels,
                out_channels=stage.out_channels,
                kernel_size=stage.kernel_size,
                weight=_tensor(state, f"body.{index}.weight"),
                bias=_tensor(state, f"body.{index}.bias"),
            )
        )

    if spec.is_aa:
        packed_weight = _tensor(state, "head.weight")
        packed_bias = _tensor(state, "head.bias")
        stage = spec.stages[-1]
        if (
            packed_weight.shape
            != (4, stage.in_channels, stage.kernel_size, stage.kernel_size)
            or packed_bias.shape != (4,)
        ):
            raise CheckpointError("AA checkpoint 的 head 形状与模型目录不匹配")
        heads = (
            LayerParameters(
                index=-3,
                in_channels=stage.in_channels,
                out_channels=1,
                kernel_size=3,
                weight=packed_weight[1:2].clone(),
                bias=packed_bias[0:1].clone(),
            ),
            LayerParameters(
                index=-2,
                in_channels=stage.in_channels,
                out_channels=1,
                kernel_size=3,
                weight=packed_weight[0:1].clone(),
                bias=packed_bias[1:2].clone(),
            ),
            LayerParameters(
                index=-1,
                in_channels=stage.in_channels,
                out_channels=1,
                kernel_size=3,
                weight=packed_weight[2:3].clone(),
                bias=packed_bias[2:3].clone(),
            ),
        )
    else:
        stage = spec.stages[-1]
        head_weight = _tensor(state, "head_weight")
        head_bias = _tensor(state, "head_bias")
        if (
            head_weight.shape
            != (
                stage.out_channels,
                stage.in_channels,
                stage.kernel_size,
                stage.kernel_size,
            )
            or head_bias.shape != (stage.out_channels,)
        ):
            raise CheckpointError("checkpoint 的 head 形状与模型目录不匹配")
        heads = (
            LayerParameters(
                index=len(spec.stages) - 1,
                in_channels=stage.in_channels,
                out_channels=stage.out_channels,
                kernel_size=stage.kernel_size,
                weight=head_weight,
                bias=head_bias,
            ),
        )

    loaded = LoadedModel(spec=spec, body=tuple(body), heads=heads)
    model = NGU2x(loaded)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise CheckpointError("checkpoint state_dict 与模型目录不匹配") from exc
    return model.eval()

