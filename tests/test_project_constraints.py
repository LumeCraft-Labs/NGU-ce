from __future__ import annotations

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_project_has_no_source_dependency_on_old_tree() -> None:
    text_files: list[Path] = []
    for directory in ("src", "tools", "tests"):
        text_files.extend(
            path
            for path in (ROOT / directory).rglob("*")
            if path.is_file() and path.suffix in {".py", ".toml", ".md", ".json"}
        )
    combined = "\n".join(
        path.read_text(encoding="utf-8", errors="strict") for path in text_files
    )
    assert "NGU-" + "ce-main" not in combined
    assert "C:" + "\\Users" not in combined


def test_text_source_uses_lf_without_bom() -> None:
    suffixes = {".py", ".toml", ".md", ".json", ".ini", ".yml", ".yaml"}
    names = {".editorconfig", "MANIFEST.in", "py.typed", "uv.lock"}
    candidates = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and ".venv" not in path.parts
        and "weights" not in path.parts
        and (path.suffix in suffixes or path.name.startswith(".git") or path.name in names)
    ]
    for path in candidates:
        data = path.read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf"), path
        assert b"\r\n" not in data, path


def test_user_docs_and_python_docstrings_are_chinese() -> None:
    chinese = re.compile(r"[\u4e00-\u9fff]")
    for path in (
        ROOT / "README.md",
        ROOT / "用户手册.md",
    ):
        assert len(chinese.findall(path.read_text(encoding="utf-8"))) >= 100, path
    for path in (
        ROOT / "docs" / "distillation.md",
        ROOT / "docs" / "onnx.md",
        ROOT / "docs" / "development.md",
        ROOT / "docs" / "mpv.md",
        ROOT / "docs" / "training_from_scratch.md",
        ROOT / "docs" / "network.md",
    ):
        assert chinese.search(path.read_text(encoding="utf-8")), path
    for directory in ("src", "tools"):
        for path in (ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                    docstring = ast.get_docstring(node)
                    if docstring:
                        assert chinese.search(docstring), f"{path}:{node.lineno}"
