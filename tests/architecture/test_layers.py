"""Enforces the dependency rule from ADR-0001: inner layers never import outer ones."""

import ast
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "cachet"

# For each layer: module prefixes it must never import.
OUTER = ("cachet.adapters", "cachet.entrypoints", "cachet.bootstrap", "cachet.config")
FORBIDDEN: dict[str, tuple[str, ...]] = {
    "domain": (
        "cachet.application",
        *OUTER,
        # the domain is pure: no I/O, frameworks or event loop
        "asyncio",
        "fastapi",
        "httpx",
        "pydantic_settings",
        "socket",
        "starlette",
        "structlog",
    ),
    "application": OUTER,
    "adapters": ("cachet.entrypoints", "cachet.bootstrap"),
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _violations(layer: str) -> list[str]:
    banned = FORBIDDEN[layer]
    found: list[str] = []
    for path in sorted((PACKAGE_ROOT / layer).rglob("*.py")):
        found.extend(
            f"{path.relative_to(PACKAGE_ROOT)} imports {name}"
            for name in sorted(_imports(path))
            if any(name == b or name.startswith(f"{b}.") for b in banned)
        )
    return found


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layer_respects_dependency_rule(layer: str) -> None:
    assert (PACKAGE_ROOT / layer).is_dir()
    assert _violations(layer) == []


def test_relative_imports_are_not_used() -> None:
    # relative imports would let a layer violation slip past the checks above
    offenders = [
        str(path.relative_to(PACKAGE_ROOT))
        for path in PACKAGE_ROOT.rglob("*.py")
        if any(
            isinstance(node, ast.ImportFrom) and node.level > 0
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
    ]
    assert offenders == []
