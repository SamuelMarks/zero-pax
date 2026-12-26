#!/usr/bin/env python3
"""Verify allowed third-party imports and bidirectional used-dependency hygiene ("only depend if you use them")."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ALLOWED_RUNTIME_PACKAGES: frozenset[str] = frozenset(
    {
        "pydantic",
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_pax",
        "zero_jax",
        "zero_chex",
        "zero_optax",
        "zero_orbax",
        "zero_grain",
    }
)

ALLOWED_TEST_ONLY_PACKAGES: frozenset[str] = frozenset(
    {
        "cdd",
        "cdd_python",
        "ml_ecosystem_snapshots",
        "pytest",
        "pytest_cov",
        "mypy",
        "interrogate",
        "ruff",
        "build",
        "editables",
        "hatchling",
        "hatch_requirements_txt",
        "pre_commit",
    }
)

FORBIDDEN_PACKAGES: frozenset[str] = frozenset(
    {
        "grain",
        "chex",
        "orbax",
        "optax",
        "ml_switcheroo",
        "numpy",
        "scipy",
        "torch",
        "tensorflow",
    }
)

DEFAULT_MANIFEST_PATHS: tuple[Path, ...] = (
    Path("requirements.txt"),
    Path("requirements-test.txt"),
    Path("requirements-dev.txt"),
)


def _discover_stdlib_modules() -> frozenset[str]:
    """Build the set of Python standard library top-level module names.

    Returns:
        Frozenset of standard library module names.
    """
    return frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names) | {"__future__"}


STDLIB: frozenset[str] = _discover_stdlib_modules()


def is_allowed_module(module_name: str, is_test: bool = False) -> bool:
    """Check whether a module import is allowed in runtime or test/script code.

    Args:
        module_name: Dotted module name being imported.
        is_test: Whether the import occurs inside `tests/` or `scripts/`.

    Returns:
        True if the top-level module is part of stdlib or the permitted package ceiling.
    """
    top_level = module_name.split(".")[0].replace("-", "_")
    if top_level in FORBIDDEN_PACKAGES:
        return False
    if top_level in STDLIB or top_level in ALLOWED_RUNTIME_PACKAGES:
        return True
    return is_test and (
        top_level in ALLOWED_TEST_ONLY_PACKAGES
        or top_level in ("tests", "scripts", "check_docstrings")
    )


def _extract_file_top_imports(tree: ast.AST) -> set[str]:
    """Extract normalized top-level module names imported inside `tree`.

    Args:
        tree: Parsed Python module AST.

    Returns:
        Set of normalized (`'-'` -> `'_'`) top-level imported module names.
    """
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0].replace("-", "_"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0].replace("-", "_"))
    return found


def check_file(file_path: Path) -> list[str]:
    """Check a single Python file for disallowed third-party imports (including dynamic imports).

    Args:
        file_path: Path to the Python source file to inspect.

    Returns:
        List of human-readable violation strings found in the file.
    """
    errors: list[str] = []
    is_test = (
        "test" in file_path.parts
        or "tests" in file_path.parts
        or "scripts" in file_path.parts
        or file_path.name.startswith("test_")
    )
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as exc:
        return [f"{file_path}: Error parsing file: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not is_allowed_module(alias.name, is_test=is_test):
                    errors.append(f"{file_path}:{node.lineno}: Disallowed import: {alias.name}")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and not is_allowed_module(node.module, is_test=is_test)
        ):
            errors.append(f"{file_path}:{node.lineno}: Disallowed import: {node.module}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and not is_allowed_module(node.args[0].value, is_test=is_test)
        ):
            errors.append(
                f"{file_path}:{node.lineno}: Disallowed dynamic import: {node.args[0].value}"
            )
    return errors


def _parse_requirements_packages(req_path: Path) -> list[tuple[int, str, str]]:
    """Parse `(lineno, raw_name, normalized_name)` entries from a requirements file.

    Ignores blank lines, `#` comments, and pip option directives such as `-r`.

    Args:
        req_path: Path to `requirements.txt`, `requirements-test.txt`, or `requirements-dev.txt`.

    Returns:
        List of `(line_number, raw_package_name, normalized_module_name)` triples.
    """
    if not req_path.is_file():
        return []
    parsed: list[tuple[int, str, str]] = []
    for idx, raw_line in enumerate(req_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([a-zA-Z0-9_\-]+)", line)
        pkg_raw = match.group(1) if match else line
        parsed.append((idx, pkg_raw, pkg_raw.replace("-", "_")))
    return parsed


def check_no_duplicate_manifest_dependencies(
    manifest_paths: Sequence[Path] = DEFAULT_MANIFEST_PATHS,
) -> list[str]:
    """Verify that no dependency is declared more than once within or across requirement manifests.

    Args:
        manifest_paths: Ordered sequence of requirement manifest paths to audit.

    Returns:
        List of violation messages for any duplicate package declarations.
    """
    seen_first: dict[str, tuple[Path, int]] = {}
    errors: list[str] = []
    for req_path in manifest_paths:
        for lineno, pkg_raw, pkg_norm in _parse_requirements_packages(req_path):
            key = pkg_norm.lower()
            prior = seen_first.get(key)
            if prior is not None:
                first_path, first_line = prior
                errors.append(
                    f"{req_path}:{lineno}: Duplicate dependency '{pkg_raw}' "
                    f"(already declared at {first_path}:{first_line})"
                )
            else:
                seen_first[key] = (req_path, lineno)
    return errors


def check_requirements_file(req_path: Path, is_test: bool = False) -> list[str]:
    """Validate that all dependencies in `req_path` belong to the allowed dependency set.

    Args:
        req_path: Path to `requirements.txt` or `requirements-test.txt`.
        is_test: Whether `req_path` is a test/dev requirements file.

    Returns:
        List of violation messages for any disallowed dependency specifications.
    """
    errors: list[str] = []
    for idx, pkg_raw, pkg_name in _parse_requirements_packages(req_path):
        if not is_allowed_module(pkg_name, is_test=is_test):
            errors.append(f"{req_path}:{idx}: Disallowed dependency: {pkg_raw}")
    return errors


def check_manifest_used_dependencies(req_path: Path, src_dir: Path) -> list[str]:
    """Verify bidirectionally that `req_path` and runtime imports in `src_dir` match 1-to-1.

    Enforces "only depend if you use them":
    1. Every package declared in `req_path` must be imported at least once under `src_dir`.
    2. Every non-stdlib, non-`zero_pax` import under `src_dir` must be declared in `req_path`.

    Args:
        req_path: Path to runtime `requirements.txt`.
        src_dir: Path to `src/` directory containing runtime source modules.

    Returns:
        List of unused-dependency or undeclared-import error messages.
    """
    if not req_path.is_file() or not src_dir.is_dir():
        return []

    declared = _parse_requirements_packages(req_path)
    declared_set = {norm for _, _, norm in declared}

    used_imports: set[str] = set()
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        used_imports |= _extract_file_top_imports(tree)

    errors: list[str] = []
    for idx, pkg_raw, pkg_norm in declared:
        if pkg_norm not in used_imports:
            errors.append(
                f"{req_path}:{idx}: Unused runtime dependency '{pkg_raw}' (0 imports in {src_dir})"
            )

    for imp in sorted(used_imports):
        if imp in STDLIB or imp == "zero_pax":
            continue
        if imp not in declared_set:
            errors.append(
                f"{src_dir}: Runtime third-party import '{imp}' is not declared in {req_path}"
            )
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Run disallowed and unused dependency checks across `src/`, `scripts/`, `tests/`, and manifests.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Exit code 0 if no disallowed or unused dependencies are found, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Check for disallowed and unused dependencies.")
    parser.add_argument(
        "filenames",
        nargs="*",
        type=Path,
        help="Files or directories to check (defaults to src/, scripts/, and tests/).",
    )
    args = parser.parse_args(argv)

    raw_filenames: list[Path] = list(args.filenames)
    target_paths: list[Path] = (
        raw_filenames if raw_filenames else [Path("src"), Path("scripts"), Path("tests")]
    )

    files_to_check: list[Path] = []
    for p in target_paths:
        if p.is_file() and p.suffix == ".py":
            files_to_check.append(p)
        elif p.is_dir():
            files_to_check.extend(sorted(p.rglob("*.py")))

    all_errors: list[str] = []
    for file_path in files_to_check:
        all_errors.extend(check_file(file_path))

    if not raw_filenames:
        all_errors.extend(check_requirements_file(Path("requirements.txt"), is_test=False))
        all_errors.extend(check_requirements_file(Path("requirements-dev.txt"), is_test=True))
        all_errors.extend(check_requirements_file(Path("requirements-test.txt"), is_test=True))
        all_errors.extend(check_no_duplicate_manifest_dependencies())
        all_errors.extend(check_manifest_used_dependencies(Path("requirements.txt"), Path("src")))

    if all_errors:
        print("Dependency hygiene check failed:")
        for error in all_errors:
            print(error)
        return 1

    print(
        "Dependency check passed: 0 disallowed imports and 100% bidirectional runtime manifest usage."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
