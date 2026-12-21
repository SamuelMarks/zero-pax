#!/usr/bin/env python3
"""AST and token-based static linter enforcing Haskell-inspired typing and zero reflection/dunder hacks."""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "Any",
        "object",
        "cast",
        "TYPE_CHECKING",
        "getattr",
        "setattr",
        "hasattr",
        "delattr",
        "vars",
        "eval",
        "exec",
        "globals",
        "locals",
        "compile",
        "__import__",
        "attrgetter",
        "itemgetter",
        "methodcaller",
        "__getattr__",
        "__setattr__",
        "__getattribute__",
        "__delattr__",
        "__dict__",
        "__class__",
        "__bases__",
        "__mro__",
        "__annotations__",
        "__subclasses__",
        "__file__",
        "__module__",
        "__members__",
        "__qualname__",
        "__code__",
        "__globals__",
        "__closure__",
        "__func__",
        "__self__",
    }
)

BANNED_DIRECT_DUNDER_CALLS: frozenset[str] = frozenset(
    {
        "__array__",
        "__bool__",
        "__call__",
        "__contains__",
        "__eq__",
        "__getitem__",
        "__hash__",
        "__iter__",
        "__len__",
        "__ne__",
        "__next__",
        "__repr__",
        "__setitem__",
        "__str__",
    }
)

_TYPE_IGNORE_REGEX: str = r"#\s*type\s*:\s*ignore\b"
_PRAGMA_NO_COVER_REGEX: str = r"#\s*pragma\s*:\s*no\s*(?:cover|branch)\b"
_NOQA_REGEX: str = r"#\s*noqa\b"


def _is_super_call(expr: ast.AST) -> bool:
    """Return True if `expr` is a `super(...)` call expression.

    Args:
        expr: Candidate receiver AST expression.

    Returns:
        True when `expr` invokes `super(...)`.
    """
    return (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "super"
    )


def check_comments(source: str, filepath: Path) -> list[str]:
    """Scan comment tokens in `source` for forbidden `type: ignore`, `pragma: no cover`, and `noqa` suppressions.

    Args:
        source: Raw Python source text.
        filepath: Source file path for diagnostic formatting.

    Returns:
        List of diagnostic violation messages.
    """
    violations: list[str] = []
    in_src = "src" in filepath.parts
    reader = io.StringIO(source).readline
    for tok in tokenize.generate_tokens(reader):
        if tok.type == tokenize.COMMENT:
            text = tok.string
            if re.search(_TYPE_IGNORE_REGEX, text):
                violations.append(
                    f"{filepath}:{tok.start[0]}: Forbidden type-ignore comment '{text.strip()}'"
                )
            elif re.search(_PRAGMA_NO_COVER_REGEX, text):
                violations.append(
                    f"{filepath}:{tok.start[0]}: Forbidden coverage pragma '{text.strip()}'"
                )
            elif in_src and re.search(_NOQA_REGEX, text):
                violations.append(
                    f"{filepath}:{tok.start[0]}: Forbidden noqa suppression in src/ '{text.strip()}'"
                )
    return violations


def _check_function_annotations(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    filepath: Path,
) -> list[str]:
    """Verify explicit parameter, variadic, and return type annotations on `node`.

    Args:
        node: Function or method AST node.
        filepath: Source file path for diagnostic formatting.

    Returns:
        List of missing annotation error strings.
    """
    violations: list[str] = []
    if node.returns is None:
        violations.append(
            f"{filepath}:{node.lineno}: Function '{node.name}' is missing a return type annotation"
        )
    all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    for idx, arg in enumerate(all_args):
        if idx == 0 and arg.arg in ("self", "cls"):
            continue
        if arg.annotation is None:
            violations.append(
                f"{filepath}:{arg.lineno}: Parameter '{arg.arg}' in '{node.name}' is missing a type annotation"
            )
    if node.args.vararg is not None and node.args.vararg.annotation is None:
        violations.append(
            f"{filepath}:{node.lineno}: Variadic '*{node.args.vararg.arg}' in '{node.name}' is missing a type annotation"
        )
    if node.args.kwarg is not None and node.args.kwarg.annotation is None:
        violations.append(
            f"{filepath}:{node.lineno}: Keyword '**{node.args.kwarg.arg}' in '{node.name}' is missing a type annotation"
        )
    return violations


def check_ast(tree: ast.AST, filepath: Path) -> list[str]:
    """Traverse `tree` and report any forbidden typing, missing annotation, or reflection constructs.

    Args:
        tree: Parsed Python AST.
        filepath: Source file path for diagnostic formatting.

    Returns:
        List of diagnostic error strings.
    """
    violations: list[str] = []

    for node in ast.walk(tree):
        lineno = node.lineno if isinstance(node, (ast.expr, ast.stmt)) else 0
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            violations.append(f"{filepath}:{lineno}: Forbidden identifier '{node.id}'")
        elif isinstance(node, ast.Attribute) and (
            (node.attr in FORBIDDEN_NAMES and node.attr != "eval") or node.attr == "__name__"
        ):
            violations.append(f"{filepath}:{lineno}: Forbidden attribute '{node.attr}'")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "builtins":
                    violations.append(f"{filepath}:{node.lineno}: Forbidden import 'builtins'")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in FORBIDDEN_NAMES and node.name != "eval":
                violations.append(
                    f"{filepath}:{node.lineno}: Forbidden dunder method '{node.name}'"
                )
            violations.extend(_check_function_annotations(node, filepath))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in BANNED_DIRECT_DUNDER_CALLS and not _is_super_call(node.func.value):
                violations.append(
                    f"{filepath}:{node.lineno}: Forbidden direct dunder call '.{node.func.attr}()'"
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES or (
                    alias.asname is not None and alias.asname in FORBIDDEN_NAMES
                ):
                    violations.append(f"{filepath}:{node.lineno}: Forbidden import '{alias.name}'")
        elif isinstance(node, ast.ClassDef) and any(kw.arg == "metaclass" for kw in node.keywords):
            violations.append(f"{filepath}:{node.lineno}: Forbidden 'metaclass' usage")

    return violations


def check_file(filepath: Path) -> list[str]:
    """Check a single Python file for AST and comment-level typing/reflection violations.

    Args:
        filepath: Path to the Python file to inspect.

    Returns:
        List of diagnostic violation messages.
    """
    source = filepath.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(filepath))
    return check_ast(tree, filepath) + check_comments(source, filepath)


def collect_python_files(paths: Sequence[str]) -> list[Path]:
    """Collect all `.py` files under the given directory or file `paths`.

    Args:
        paths: Sequence of directory or file path strings.

    Returns:
        Sorted list of `Path` objects pointing to `.py` files.
    """
    result: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file() and p.suffix == ".py":
            result.append(p)
        elif p.is_dir():
            result.extend(sorted(p.rglob("*.py")))
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for typing and reflection hack verification.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Exit code (`0` if clean, `1` if violations found).
    """
    parser = argparse.ArgumentParser(description="Lint typing and reflection hacks.")
    parser.add_argument(
        "paths",
        nargs="*",
        default=["src", "scripts", "tests"],
        help="Paths to scan (default: src scripts tests).",
    )
    args = parser.parse_args(argv)

    files = collect_python_files(args.paths)
    all_violations: list[str] = []
    for fpath in files:
        all_violations.extend(check_file(fpath))

    if all_violations:
        print("Typing and reflection lint failed:")
        for v in all_violations:
            print(f"  {v}")
        return 1

    print(f"Typing and reflection lint passed across {len(files)} files (0 violations).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
