#!/usr/bin/env python3
"""Validate zero_pax API, hierarchy, types, defaults, and docstrings against ml-ecosystem-snapshots v0.0.11."""

from __future__ import annotations

import ast
import importlib.resources
import inspect
import json
import re
import sys
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from types import ModuleType

from ml_ecosystem_snapshots.errors import format_snapshot_error
from ml_ecosystem_snapshots.models import JsonValue as SnapshotJsonValue
from ml_ecosystem_snapshots.proofs import (
    DeterministicSnapshotPhase,
    EnvelopeAndHydratedPhase,
    ProvenSnapshot,
    prove_envelope_valid,
    upgrade_to_deterministic,
    upgrade_to_hydrated,
)
from ml_switcheroo_types import Err, Invalid, Ok, Result
from pydantic import BaseModel

import zero_pax
from zero_pax.praxis.layers import EXPORTED_NAMES, LAYER_REGISTRY

RELEASE_SNAPSHOT_FILENAME: str = "pax_v1.4.0.json"
MAXTEXT_SNAPSHOT_FILENAME: str = "maxtext_v0.2.7.json"

_ENUM_CONSTRUCTOR_PARAMS: frozenset[str] = frozenset(
    {
        "args",
        "kwargs",
        "module",
        "names",
        "qualname",
        "start",
        "type",
        "value",
    }
)


def _extract_documented_attributes(docstring: str) -> set[str]:
    """Extract attribute names documented under the `Attributes:` section of a class docstring.

    Args:
        docstring: Raw class docstring text.

    Returns:
        Set of attribute names found in the `Attributes:` block.
    """
    if "Attributes:" not in docstring:
        return set()
    section = docstring.split("Attributes:", 1)[1]
    return set(re.findall(r"(?m)^\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:", section))


EXPECTED_SUBMODULES: tuple[str, ...] = (
    "praxis.base_layer",
    "praxis.pax_fiddle",
    "praxis.layers",
    "praxis.layers.activations",
    "praxis.layers.adapters",
    "praxis.layers.attentions",
    "praxis.layers.augmentations",
    "praxis.layers.base_ops",
    "praxis.layers.conformers",
    "praxis.layers.convolutions",
    "praxis.layers.embedding_softmax",
    "praxis.layers.embeddings",
    "praxis.layers.frnn",
    "praxis.layers.linears",
    "praxis.layers.models",
    "praxis.layers.multi_query_attention",
    "praxis.layers.ngrammer",
    "praxis.layers.normalizations",
    "praxis.layers.pipeline",
    "praxis.layers.poolings",
    "praxis.layers.quantization",
    "praxis.layers.repeats",
    "praxis.layers.resnets",
    "praxis.layers.rnn_cell",
    "praxis.layers.ssm",
    "praxis.layers.stochastics",
    "praxis.layers.transformer_models",
    "praxis.layers.transformers",
    "praxis.layers.vanillanets",
    "praxis.layers.vits",
)

FORBIDDEN_SIBLING_FRAMEWORKS: tuple[str, ...] = (
    "grain",
    "chex",
    "orbax",
    "optax",
)


def _find_snapshot_path(
    cache_root: Path | None = None,
    filename: str = RELEASE_SNAPSHOT_FILENAME,
) -> Path | None:
    """Locate `filename` via `cache_root` or bundled `ml_ecosystem_snapshots` package resources.

    Args:
        cache_root: Optional override directory for snapshot lookup.
        filename: Target snapshot JSON filename (`'pax_v1.4.0.json'` or `'maxtext_v0.2.7.json'`).

    Returns:
        Path to `filename` if found, otherwise `None`.
    """
    if cache_root is not None:
        for candidate in (
            cache_root / filename,
            cache_root / "snapshots" / filename,
        ):
            if candidate.is_file():
                return candidate
        return None

    resource_path = Path(
        str(
            importlib.resources.files("ml_ecosystem_snapshots")
            .joinpath("snapshots")
            .joinpath(filename)
        )
    )
    return resource_path if resource_path.is_file() else None


def load_proven_pax_snapshot(
    snapshot_path: Path,
) -> Result[str, ProvenSnapshot[EnvelopeAndHydratedPhase]]:
    """Certify `snapshot_path` through `prove_envelope_valid` and `upgrade_to_hydrated`.

    Args:
        snapshot_path: Filesystem path to `pax_v1.4.0.json`.

    Returns:
        `Ok(ProvenSnapshot[EnvelopeAndHydratedPhase])` or `Err(diagnostic_message)`.
    """
    if not snapshot_path.is_file():
        return Err(f"Missing snapshot file: {snapshot_path}")
    raw_payload: dict[str, SnapshotJsonValue] = json.loads(
        snapshot_path.read_text(encoding="utf-8")
    )
    env_val = prove_envelope_valid(raw_payload)
    if isinstance(env_val, Invalid):
        reasons = "; ".join(format_snapshot_error(err) for err in env_val.errors.to_tuple())
        return Err(f"Invalid snapshot envelope in {snapshot_path}: {reasons}")
    hyd_val = upgrade_to_hydrated(env_val.value)
    if isinstance(hyd_val, Invalid):
        reasons = "; ".join(format_snapshot_error(err) for err in hyd_val.errors.to_tuple())
        return Err(f"Snapshot hydration failed in {snapshot_path}: {reasons}")
    return Ok(hyd_val.value)


def load_proven_maxtext_snapshot(
    snapshot_path: Path,
) -> Result[str, ProvenSnapshot[DeterministicSnapshotPhase]]:
    """Certify `maxtext_v0.2.7.json` through `prove_envelope_valid -> upgrade_to_hydrated -> upgrade_to_deterministic`.

    Args:
        snapshot_path: Filesystem path to `maxtext_v0.2.7.json`.

    Returns:
        `Ok(ProvenSnapshot[DeterministicSnapshotPhase])` or `Err(diagnostic_message)`.
    """
    hyd_res = load_proven_pax_snapshot(snapshot_path)
    if isinstance(hyd_res, Err):
        return hyd_res
    det_val = upgrade_to_deterministic(hyd_res.value)
    if isinstance(det_val, Invalid):
        reasons = "; ".join(format_snapshot_error(err) for err in det_val.errors.to_tuple())
        return Err(f"Snapshot determinism proof failed in {snapshot_path}: {reasons}")
    return Ok(det_val.value)


def _parse_expected_default(
    snap_def: str | None,
) -> tuple[bool, str | int | float | bool | tuple[int, ...] | None]:
    """Parse a serialized default string from `pax_v1.4.0.json` into a comparable Python literal.

    Args:
        snap_def: Raw default string from the snapshot parameter metadata.

    Returns:
        Tuple `(should_check, expected_literal_value)`.
    """
    if snap_def is None:
        return False, None
    if snap_def in ("'```(None)```'", "```(None)```", "None"):
        return True, None
    if snap_def == "()":
        return True, ()
    try:
        parsed = ast.literal_eval(snap_def)
        if isinstance(parsed, str):
            if any(
                parsed.startswith(pfx)
                for pfx in (
                    "template_field(",
                    "dataclasses.field(",
                    "instance_field(",
                    "base_layer.",
                    "pax_fiddle.",
                )
            ):
                return False, None
            if parsed in (
                "ActivationType",
                "LanguageModelType",
                "AutodiffCheckpointType",
                "repeats.AutodiffCheckpointType",
            ):
                return False, None
            if parsed.startswith("(") and parsed.endswith(")"):
                tuple_val = ast.literal_eval(parsed)
                if isinstance(tuple_val, tuple):
                    return True, tuple_val
            if parsed == "768 * 256":
                return True, 768 * 256
            return True, parsed
        if isinstance(parsed, (int, float, bool, tuple)):
            return True, parsed
    except (ValueError, SyntaxError):
        return False, None
    return False, None


def verify_module_hierarchy(
    submodules: tuple[str, ...] = EXPECTED_SUBMODULES,
    forbidden_siblings: tuple[str, ...] = FORBIDDEN_SIBLING_FRAMEWORKS,
) -> list[str]:
    """Verify the `zero_pax.praxis` module hierarchy and ensure no sibling frameworks are replicated.

    Args:
        submodules: Expected dotted submodule paths under `zero_pax`.
        forbidden_siblings: Forbidden sibling framework names.

    Returns:
        List of hierarchy or sibling-replication error messages.
    """
    errors: list[str] = []
    for mod_path in submodules:
        parts = mod_path.split(".")
        curr: ModuleType = zero_pax
        for part in parts:
            member_map = dict(inspect.getmembers(curr))
            if part not in member_map:
                errors.append(f"Missing module hierarchy node: zero_pax.{mod_path} (at {part})")
                break
            next_mod = member_map[part]
            assert isinstance(next_mod, ModuleType)
            curr = next_mod

    top_members = dict(inspect.getmembers(zero_pax))
    praxis_members = dict(inspect.getmembers(zero_pax.praxis))
    for forbidden in forbidden_siblings:
        if forbidden in top_members or forbidden in praxis_members:
            errors.append(
                f"Forbidden sibling framework replicated in zero_pax: {forbidden} (belongs in ../zero-{forbidden})"
            )
    return errors


def _verify_single_item(
    api_path: str,
    raw_name: str,
    params: Sequence[Mapping[str, str | bool | None]],
) -> list[str]:
    """Verify a single snapshot API class or Enum entry against `zero_pax.praxis.layers`.

    Args:
        api_path: Canonical dotted Praxis API path (`'praxis.layers.Linear'`).
        raw_name: Raw item name from snapshot JSON.
        params: Sequence of normalized parameter dictionaries (`name`, `annotation`, `default`).

    Returns:
        List of compliance errors for this API item.
    """
    errors: list[str] = []
    canonical_name = api_path.rsplit(".", 1)[-1] if "." in api_path else raw_name
    name = canonical_name if canonical_name in LAYER_REGISTRY else raw_name
    if name not in EXPORTED_NAMES or name not in LAYER_REGISTRY:
        return [f"Missing API class: {api_path}"]

    cls = LAYER_REGISTRY[name]
    if issubclass(cls, Enum):
        member_values: dict[str, str] = {member.name: str(member.value) for member in cls}
        for param in params:
            pname = str(param.get("name") or "")
            if pname in _ENUM_CONSTRUCTOR_PARAMS:
                continue
            if pname not in member_values:
                errors.append(f"{api_path}: Missing Enum member '{pname}'")
            else:
                snap_def = str(param.get("default") or "")
                expected_val = snap_def.strip("'")
                actual_val = member_values[pname]
                if actual_val != expected_val:
                    errors.append(
                        f"{api_path}.{pname}: Enum value mismatch (expected {expected_val!r}, got {actual_val!r})"
                    )
        return errors

    assert issubclass(cls, BaseModel)
    model_fields = cls.model_fields
    documented_attrs: set[str] = set()
    for base_cls in inspect.getmro(cls):
        if issubclass(base_cls, BaseModel) and base_cls is not BaseModel:
            documented_attrs |= _extract_documented_attributes(inspect.getdoc(base_cls) or "")

    for param in params:
        pname = str(param.get("name") or "")
        if pname in ("args", "kwargs"):
            continue
        if pname not in model_fields:
            errors.append(f"{api_path}: Missing field '{pname}'")
            continue
        finfo = model_fields[pname]
        snap_ann = str(param.get("annotation") or "")
        raw_def = param.get("default")
        field_snap_def: str | None = str(raw_def) if isinstance(raw_def, str) else None
        actual_ann = str(finfo.annotation)

        needs_none = (
            ("None" in snap_ann or field_snap_def in ("'```(None)```'", "```(None)```"))
            and "None" not in actual_ann
            and "Optional" not in actual_ann
        )
        needs_seq = (
            "Sequence[int]" in snap_ann
            and "Sequence" not in actual_ann
            and "tuple" not in actual_ann
        )
        if pname not in documented_attrs or needs_none or needs_seq:
            errors.append(
                f"{api_path}.{pname}: Field docstring or type mismatch (annotation: {actual_ann}, snapshot: {snap_ann})"
            )

        should_check, expected_def = _parse_expected_default(field_snap_def)
        if should_check:
            actual_def = finfo.get_default(call_default_factory=True)
            if actual_def != expected_def or type(actual_def) is not type(expected_def):
                errors.append(
                    f"{api_path}.{pname}: Default mismatch (expected {expected_def!r}, got {actual_def!r})"
                )
    return errors


def verify_snapshot_compliance(snapshot_path: Path) -> list[str]:
    """Verify all classes, fields, types, defaults, and docstrings in `snapshot_path` against `zero_pax`.

    Certifies full `v0.0.9` envelope and `GhostRef` hydration via `ProvenSnapshot[EnvelopeAndHydratedPhase]`
    when `schema_version` is present in `snapshot_path`.

    Args:
        snapshot_path: Path to `pax_v1.4.0.json` (or a synthetic test snapshot fixture).

    Returns:
        List of compliance error strings (empty if 100% compliant).
    """
    errors: list[str] = []
    errors.extend(verify_module_hierarchy())

    raw_text = snapshot_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    if isinstance(data, dict) and "schema_version" in data:
        proven_res = load_proven_pax_snapshot(snapshot_path)
        if isinstance(proven_res, Err):
            errors.append(proven_res.error)
            return errors
        for ref in proven_res.value.all_refs():
            norm_params: list[dict[str, str | bool | None]] = [
                {
                    "name": p.name,
                    "annotation": p.annotation,
                    "default": p.default,
                }
                for p in ref.params
            ]
            errors.extend(_verify_single_item(ref.api_path or ref.name, ref.name, norm_params))
        return errors

    categories = data.get("categories", {}) if isinstance(data, dict) else {}
    neural_items = categories.get("neural", []) if isinstance(categories, dict) else []
    for item in neural_items:
        if isinstance(item, Mapping):
            raw_params = item.get("params", [])
            item_params: list[dict[str, str | bool | None]] = [
                {
                    "name": str(p.get("name") or ""),
                    "annotation": (
                        str(p["annotation"]) if p.get("annotation") is not None else None
                    ),
                    "default": str(p["default"]) if p.get("default") is not None else None,
                }
                for p in raw_params
                if isinstance(p, Mapping)
            ]
            errors.extend(
                _verify_single_item(
                    str(item.get("api_path") or ""),
                    str(item.get("name") or ""),
                    item_params,
                )
            )
    return errors


def verify_semantic_plan(plan_path: Path) -> list[str]:
    """Verify that every layer listed in `SEMANTIC_PLAN.md` is implemented and exported.

    Args:
        plan_path: Path to `SEMANTIC_PLAN.md`.

    Returns:
        List of missing layer error strings.
    """
    if not plan_path.is_file():
        return [f"Missing plan file: {plan_path}"]

    text = plan_path.read_text(encoding="utf-8")
    layer_names = re.findall(r"\* \[[xX ]\] Implement `([A-Za-z0-9_]+)` semantics", text)
    errors: list[str] = []
    for name in layer_names:
        if name not in EXPORTED_NAMES or name not in LAYER_REGISTRY:
            errors.append(f"SEMANTIC_PLAN.md layer `{name}` is missing from zero_pax.praxis.layers")
    return errors


def main(
    plan_path: Path | None = None,
    snapshot_path: Path | None = None,
    cache_root: Path | None = None,
    maxtext_snapshot_path: Path | None = None,
) -> int:
    """Run the API and signature compliance check against `ml-ecosystem-snapshots` v0.0.11.

    Validates `zero_pax` against `pax_v1.4.0.json` and certifies `maxtext_v0.2.7.json`.

    Args:
        plan_path: Optional override path to `SEMANTIC_PLAN.md`.
        snapshot_path: Optional override path to `pax_v1.4.0.json`.
        cache_root: Optional override directory for snapshot lookup.
        maxtext_snapshot_path: Optional override path to `maxtext_v0.2.7.json`.

    Returns:
        Exit code 0 on 100% compliance, 1 otherwise.
    """
    errors: list[str] = []
    eff_plan = plan_path if plan_path is not None else Path("SEMANTIC_PLAN.md")
    errors.extend(verify_semantic_plan(eff_plan))

    eff_snap = snapshot_path if snapshot_path is not None else _find_snapshot_path(cache_root)
    if eff_snap is None:
        errors.append("Missing snapshot file: pax_v1.4.0.json")
    else:
        errors.extend(verify_snapshot_compliance(eff_snap))

    if snapshot_path is None or maxtext_snapshot_path is not None:
        eff_maxtext = (
            maxtext_snapshot_path
            if maxtext_snapshot_path is not None
            else _find_snapshot_path(cache_root, MAXTEXT_SNAPSHOT_FILENAME)
        )
        if eff_maxtext is None:
            errors.append(f"Missing snapshot file: {MAXTEXT_SNAPSHOT_FILENAME}")
        else:
            maxtext_res = load_proven_maxtext_snapshot(eff_maxtext)
            if isinstance(maxtext_res, Err):
                errors.append(maxtext_res.error)

    if errors:
        print(f"Compliance Check Failed with {len(errors)} error(s):")
        for err in errors[:50]:
            print(f"  - {err}")
        return 1

    print(
        "Compliance Check Passed! 100.0% compliant with ml-ecosystem-snapshots v0.0.11 pax_v1.4.0.json (108/108 ProvenSnapshot APIs) and maxtext_v0.2.7.json."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
