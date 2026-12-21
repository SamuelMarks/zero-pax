#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

_is_ready_venv() {
  local venv_dir="$1"
  [ -x "$venv_dir/bin/python3" ] || return 1
  if [ -f "$venv_dir/.ready_v140" ]; then
    [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
    return 0
  fi
  "$venv_dir/bin/python3" -c '
import sys
if sys.version_info < (3, 10):
    raise SystemExit(1)
import build, hatch_requirements_txt, hatchling, interrogate, ml_ecosystem_snapshots, ml_switcheroo_compiler, ml_switcheroo_ir, ml_switcheroo_types, mypy, pydantic, pytest, zero_chex, zero_grain, zero_jax, zero_optax, zero_orbax
' >/dev/null 2>&1 || return 1
  [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
  touch "$venv_dir/.ready_v140" 2>/dev/null || true
  return 0
}

_bootstrap_venv() {
  local target_venv="$1"
  local uv_bin=""
  if [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  fi

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --seed --python 3.12 --clear "$target_venv" >/dev/null
    "$uv_bin" pip install --python "$target_venv/bin/python" --quiet \
      pytest pytest-cov mypy ruff interrogate pydantic typing-extensions \
      build hatchling hatch-requirements-txt editables
    "$uv_bin" pip install --python "$target_venv/bin/python" --quiet \
      "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
    if [ -d "$REPO_ROOT/../griffe/packages/griffelib" ]; then
      "$uv_bin" pip install --python "$target_venv/bin/python" --quiet --no-deps \
        -e "$REPO_ROOT/../griffe/packages/griffelib" \
        -e "$REPO_ROOT/../griffe/packages/griffecli" \
        -e "$REPO_ROOT/../griffe"
    else
      "$target_venv/bin/pip" install --quiet --ignore-requires-python --no-deps \
        "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
        "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
        "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
    fi
    "$uv_bin" pip install --python "$target_venv/bin/python" --quiet \
      "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl" \
      "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl" \
      "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl"
    "$uv_bin" pip install --python "$target_venv/bin/python" --quiet --no-deps \
      "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl" \
      "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.1/zero_jax-0.12.1-py3-none-any.whl" \
      "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl" \
      "zero-optax @ https://github.com/SamuelMarks/zero-optax/releases/download/v0.2.9/zero_optax-0.2.9-py3-none-any.whl" \
      "zero-orbax @ https://github.com/SamuelMarks/zero-orbax/releases/download/v0.12.13/zero_orbax-0.12.13-py3-none-any.whl" \
      "zero-grain @ https://github.com/SamuelMarks/zero-grain/releases/download/v0.2.19/zero_grain-0.2.19-py3-none-any.whl"
  else
    python3 -m venv "$target_venv"
    "$target_venv/bin/pip" install --quiet --upgrade pip
    "$target_venv/bin/pip" install --quiet \
      pytest pytest-cov mypy ruff interrogate pydantic typing-extensions \
      build hatchling hatch-requirements-txt editables \
      "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
    "$target_venv/bin/pip" install --quiet \
      "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl" \
      "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl" \
      "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl"
    "$target_venv/bin/pip" install --quiet --no-deps \
      "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl" \
      "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.1/zero_jax-0.12.1-py3-none-any.whl" \
      "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl" \
      "zero-optax @ https://github.com/SamuelMarks/zero-optax/releases/download/v0.2.9/zero_optax-0.2.9-py3-none-any.whl" \
      "zero-orbax @ https://github.com/SamuelMarks/zero-orbax/releases/download/v0.12.13/zero_orbax-0.12.13-py3-none-any.whl" \
      "zero-grain @ https://github.com/SamuelMarks/zero-grain/releases/download/v0.2.19/zero_grain-0.2.19-py3-none-any.whl"
  fi
}

if [ "${1:-}" = "--exec" ]; then
  shift
  ACTIVE_VENV=""
  if _is_ready_venv "$REPO_ROOT/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/.venv"
  elif _is_ready_venv "/Volumes/UserCache/venvs/zero-pax__.venv"; then
    ACTIVE_VENV="/Volumes/UserCache/venvs/zero-pax__.venv"
  else
    CACHE_BASE="${PRE_COMMIT_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/pre-commit}"
    mkdir -p "$CACHE_BASE"
    CACHE_VENV="$CACHE_BASE/zero-pax-py312"
    if ! _is_ready_venv "$CACHE_VENV"; then
      _bootstrap_venv "$CACHE_VENV"
    fi
    ACTIVE_VENV="$CACHE_VENV"
  fi

  export PATH="$ACTIVE_VENV/bin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  exec "$@"
fi

echo "Setting up local editable environment..."
pip uninstall -y zero-flax ml-switcheroo >/dev/null 2>&1 || true
pip install build hatchling hatch-requirements-txt editables pydantic
pip install https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl
pip install https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl
pip install https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl
pip install https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl || true
pip install --no-deps https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl
pip install --no-deps \
  "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.1/zero_jax-0.12.1-py3-none-any.whl" \
  "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl" \
  "zero-optax @ https://github.com/SamuelMarks/zero-optax/releases/download/v0.2.9/zero_optax-0.2.9-py3-none-any.whl" \
  "zero-orbax @ https://github.com/SamuelMarks/zero-orbax/releases/download/v0.12.13/zero_orbax-0.12.13-py3-none-any.whl" \
  "zero-grain @ https://github.com/SamuelMarks/zero-grain/releases/download/v0.2.19/zero_grain-0.2.19-py3-none-any.whl"
pip install --no-deps -e .
echo "Done!"
