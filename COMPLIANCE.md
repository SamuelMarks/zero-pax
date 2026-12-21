# API Compliance Declaration

`zero-pax` is a pure-Python implementation of Google's Pax / Praxis (`pax_v1.4.0`) built over `pydantic`, `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), `ml-switcheroo-compiler` (`v0.0.7`), and the sibling `zero-{jax,chex,optax,orbax,grain}` ecosystem.
All mathematical, autodiff, data-pipeline, optimizer, and checkpointing computations evaluate in pure Python with zero runtime `numpy` or C/C++ extension dependencies.

- **100% Snapshot API Compliance**: Verified against `ml-ecosystem-snapshots` `v0.0.11` (`pax_v1.4.0.json`, 108/108 `ProvenSnapshot` items, module hierarchy, field annotations, defaults, and docstrings, plus `maxtext_v0.2.7.json` deterministic `ProvenSnapshot` certification).
- **100% Documentation Coverage**: Maintained across `src/`, `scripts/`, and `tests/` (verified via `interrogate -f 100` and `scripts/check_docstrings.py` for every file, module, class, attribute, function, argument, return/yield, and direct `Raises:`).
- **100% Test Coverage**: Maintained across `src/zero_pax` and `scripts` (100% function, line, and branch coverage verified via `pytest --cov-branch --cov-fail-under=100` and `scripts/check_function_coverage.py`).
- **Haskell-Inspired Strong Typing**: Maintained (`mypy --strict`, zero `Any`, zero `object`, zero `cast`, zero `TYPE_CHECKING`, zero `getattr`/`setattr`/`hasattr`/`delattr`/dunder reflection hacks, zero `# type: ignore`, zero `# pragma: no cover`, and a single closed `ZeroPaxDomainError` sum type + `ZeroPaxError` exception hierarchy).
- **Strict Dependency Policy ("Only Depend If You Use Them")**:
  - Runtime dependencies (`requirements.txt`): `pydantic`, `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), `ml-switcheroo-compiler` (`v0.0.7`), `zero-jax` (`v0.12.1`), `zero-chex` (`v0.1.92`), `zero-optax` (`v0.2.9`), `zero-orbax` (`v0.12.13`), and `zero-grain` (`v0.2.19`) (100% bidirectionally verified by `scripts/check_dependencies.py`).
  - Test/Dev/CI dependencies (`requirements-test.txt`, `requirements-dev.txt`): `ml-ecosystem-snapshots` (`v0.0.11`), `cdd-python`, `pytest`, `pytest-cov`, `mypy`, `ruff`, `pre-commit`, `interrogate`, `build`, `hatchling`, `hatch-requirements-txt`, `editables`.
  - Omitted unused wheels: `ml-switcheroo` (`v0.0.7`) is intentionally omitted because `zero-pax` does not invoke its CST transpiler.
