"""NGU-PyTorch 的 checkpoint 与模型元数据命令行界面。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .catalog import MODES, QUALITIES, load_catalog
from .checkpoint import checkpoint_filename, load_checkpoint, save_checkpoint
from .model import NGU2x


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def _checkpoint_command(args: argparse.Namespace) -> int:
    option = args.option if args.option is not None else 0
    model = NGU2x.from_weights(
        args.weights_root,
        mode=args.mode,
        quality=args.quality,
        option=option,
    ).eval()
    output_path = args.output
    if output_path is None:
        output_path = Path("outputs") / checkpoint_filename(
            args.mode,
            args.quality,
            option,
            scale=2,
            include_option=args.option is not None,
        )
    output = save_checkpoint(model, output_path)
    print(output)
    return 0


def _inspect_command(args: argparse.Namespace) -> int:
    model = load_checkpoint(args.checkpoint)
    state = model.state_dict()
    print(
        json.dumps(
            {
                "model_id": model.model_id,
                "mode": model.mode,
                "quality": model.quality,
                "option": model.option,
                "body_stages": len(model.body),
                "aa": model.is_aa,
                "dtype": str(model.dtype),
                "parameter_count": sum(tensor.numel() for tensor in state.values()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _catalog_command(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    selected = catalog.quality_models(args.quality)
    for model in selected:
        print(model.id)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    checkpoint = subparsers.add_parser(
        "checkpoint",
        help="生成安全的 FP32 PTH state dict checkpoint",
    )
    checkpoint.add_argument(
        "--weights-root",
        type=Path,
        default=Path("weights/fp32"),
        help="FP32 权重档目录",
    )
    checkpoint.add_argument("--mode", choices=MODES, default="sharp", help="NGU 模式")
    checkpoint.add_argument(
        "--quality",
        choices=QUALITIES,
        default="very_high",
        help="模型质量档",
    )
    checkpoint.add_argument(
        "--option",
        type=int,
        default=None,
        help="sharp option；省略时使用 0 且文件名不带 opt",
    )
    checkpoint.add_argument(
        "--output",
        type=Path,
        help="PTH 输出路径；省略时自动写入 outputs/NGU_ce_*_vhigh_x2.pth",
    )
    checkpoint.set_defaults(handler=_checkpoint_command)

    inspect = subparsers.add_parser("inspect", help="检查项目 checkpoint")
    inspect.add_argument("checkpoint", type=Path, help="项目 PTH checkpoint 路径")
    inspect.set_defaults(handler=_inspect_command)

    catalog = subparsers.add_parser("catalog", help="列出已审计的模型 id")
    catalog.add_argument(
        "--quality",
        choices=QUALITIES,
        default="very_high",
        help="要列出的模型质量档",
    )
    catalog.set_defaults(handler=_catalog_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"ngu-pytorch: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

