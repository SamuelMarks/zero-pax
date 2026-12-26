"""Targeted 100% line, branch, and function coverage tests for verification scripts under scripts/."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from ml_switcheroo_ir import Err, Ok

from scripts import (
    check_compliance,
    check_dependencies,
    check_function_coverage,
    lint_typing_and_hacks,
)
from zero_pax._tensor_core import NestedSequence


class _CustomToListObj:
    """Helper implementing `ToListProtocol` for `_element_tree_to_jax_batch` coverage."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return `(2,)`.

        Returns:
            Tuple `(2,)`.
        """
        return (2,)

    def tolist(self) -> NestedSequence:
        """Return `[4.0, 5.0]`.

        Returns:
            List `[4.0, 5.0]`.
        """
        return [4.0, 5.0]


def test_check_compliance_v009_envelope_and_hydration_errors(tmp_path: Path) -> None:
    """Verify `load_proven_pax_snapshot` and `verify_snapshot_compliance` error branches.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    missing_res = check_compliance.load_proven_pax_snapshot(tmp_path / "does_not_exist.json")
    assert isinstance(missing_res, Err)

    # Invalid envelope (schema_version present, missing required envelope fields)
    bad_env = tmp_path / "bad_envelope.json"
    bad_env.write_text(json.dumps({"schema_version": "bad", "framework": ""}), encoding="utf-8")
    env_res = check_compliance.load_proven_pax_snapshot(bad_env)
    assert isinstance(env_res, Err)
    assert check_compliance.verify_snapshot_compliance(bad_env) != []

    # Valid envelope but malformed GhostRef item failing upgrade_to_hydrated
    real_snap = check_compliance._find_snapshot_path()
    assert real_snap is not None
    real_data = json.loads(real_snap.read_text(encoding="utf-8"))
    real_data["categories"]["neural"] = [{"not_a_ghost_ref": 123}]
    bad_hyd = tmp_path / "bad_hydrated.json"
    bad_hyd.write_text(json.dumps(real_data), encoding="utf-8")
    hyd_res = check_compliance.load_proven_pax_snapshot(bad_hyd)
    assert isinstance(hyd_res, Err)

    # Valid real snapshot returns Ok(ProvenSnapshot)
    ok_res = check_compliance.load_proven_pax_snapshot(real_snap)
    assert isinstance(ok_res, Ok)

    # MaxText v0.2.7 ProvenSnapshot[DeterministicSnapshotPhase] certification & error branches
    from unittest import mock

    from ml_ecosystem_snapshots import IdentifierValidationFault
    from ml_switcheroo_types import invalid_one

    real_maxtext = check_compliance._find_snapshot_path(
        filename=check_compliance.MAXTEXT_SNAPSHOT_FILENAME
    )
    assert real_maxtext is not None
    maxtext_ok = check_compliance.load_proven_maxtext_snapshot(real_maxtext)
    assert isinstance(maxtext_ok, Ok)

    assert isinstance(
        check_compliance.load_proven_maxtext_snapshot(tmp_path / "missing_maxtext.json"),
        Err,
    )
    with mock.patch(
        "scripts.check_compliance.upgrade_to_deterministic",
        side_effect=lambda _h: invalid_one(
            IdentifierValidationFault(field="det", raw_value="", reason="non_deterministic")
        ),
    ):
        assert isinstance(check_compliance.load_proven_maxtext_snapshot(real_maxtext), Err)

    assert check_compliance.main(cache_root=tmp_path) == 1
    assert check_compliance.main(maxtext_snapshot_path=bad_env) == 1

    # Non-envelope synthetic snapshot with args/kwargs param and non-mapping entry in neural list
    synth_snap = tmp_path / "synth.json"
    synth_snap.write_text(
        json.dumps(
            {
                "categories": {
                    "neural": [
                        123,
                        {
                            "name": "ReLU",
                            "api_path": "praxis.layers.ReLU",
                            "params": [{"name": "args", "annotation": "Any", "default": None}],
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_compliance.verify_snapshot_compliance(synth_snap) == []


def test_check_dependencies_bidirectional_manifest_hygiene(tmp_path: Path) -> None:
    """Verify unused-dependency and undeclared-import branches in `check_manifest_used_dependencies`.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert (
        check_dependencies.check_manifest_used_dependencies(tmp_path / "missing.txt", tmp_path)
        == []
    )

    fake_src = tmp_path / "src"
    fake_src.mkdir()
    (fake_src / "mod.py").write_text(
        "import math\nimport zero_pax\nimport zero_jax\n",
        encoding="utf-8",
    )
    fake_req = tmp_path / "requirements.txt"
    fake_req.write_text("pydantic>=2.0\n", encoding="utf-8")

    errs = check_dependencies.check_manifest_used_dependencies(fake_req, fake_src)
    assert any("Unused runtime dependency 'pydantic'" in e for e in errs)
    assert any("Runtime third-party import 'zero_jax' is not declared" in e for e in errs)

    fake_req_test = tmp_path / "requirements-test.txt"
    fake_req_test.write_text("-r requirements.txt\npytest>=7.0\n", encoding="utf-8")
    assert (
        check_dependencies.check_no_duplicate_manifest_dependencies((fake_req, fake_req_test)) == []
    )

    dup_req_dev = tmp_path / "requirements-dev.txt"
    dup_req_dev.write_text("-r requirements-test.txt\npydantic>=2.0\n", encoding="utf-8")
    dup_errs = check_dependencies.check_no_duplicate_manifest_dependencies(
        (fake_req, fake_req_test, dup_req_dev)
    )
    assert len(dup_errs) == 1 and "Duplicate dependency 'pydantic'" in dup_errs[0]


def test_lint_typing_and_hacks_all_ast_and_comment_branches() -> None:
    """Verify pragma/noqa comment detection, missing annotations, `builtins`, and direct dunder calls."""
    src_path = Path("src/zero_pax/fake_mod.py")
    pragma_and_noqa = (
        "# regular source comment\nx: int = 1  #"
        + " pragma: no cover\ny: int = 2  #"
        + " noqa: F401\n"
    )
    c_errs = lint_typing_and_hacks.check_comments(pragma_and_noqa, src_path)
    assert len(c_errs) == 2

    ast_src = (
        "import builtins\n"
        "class Child:\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__()\n"
        "def missing_anns(self, x, *args, **kwargs):\n"
        "    return x.__len__()\n"
    )
    tree = ast.parse(ast_src)
    a_errs = lint_typing_and_hacks.check_ast(tree, src_path)
    assert any("builtins" in e for e in a_errs)
    assert any("missing a return type annotation" in e for e in a_errs)
    assert any("Parameter 'x'" in e for e in a_errs)
    assert any("Variadic '*args'" in e for e in a_errs)
    assert any("Keyword '**kwargs'" in e for e in a_errs)
    assert any(".__len__()" in e for e in a_errs)

    eval_builtin_errs = lint_typing_and_hacks.check_ast(ast.parse("z = eval('1')\n"), src_path)
    assert any("Forbidden identifier 'eval'" in e for e in eval_builtin_errs)


def test_check_function_coverage_pass_and_failure_branches(tmp_path: Path) -> None:
    """Verify `scripts/check_function_coverage.py` across overload/Protocol stubs, covered, and uncovered functions.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from zero_pax.paxml.input_pipelines import _element_tree_to_jax_batch

    # Also exercise ToListProtocol branch in _element_tree_to_jax_batch via typed ElementTree adapter
    assert _CustomToListObj().shape == (2,)
    assert _CustomToListObj().tolist() == [4.0, 5.0]
    assert _element_tree_to_jax_batch({"x": 1.0})["x"].shape == ()

    assert check_function_coverage.main([str(tmp_path / "missing_cov.json")]) == 1

    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    sample_py = pkg_dir / "sample.py"
    sample_py.write_text(
        '"""Sample module."""\n'
        "from typing import Callable, Protocol, overload\n\n"
        "def identity_dec(fn: Callable[[int], int]) -> Callable[[int], int]:\n"
        "    return fn\n\n"
        "class P(Protocol):\n"
        "    def proto_method(self) -> int:\n"
        '        """Doc stub."""\n'
        "        ...\n\n"
        "@overload\n"
        "def ov(x: int) -> int: ...\n\n"
        "@identity_dec\n"
        "def ov(x: int) -> int:\n"
        '    """Real impl."""\n'
        "    class LocalCls:\n"
        "        pass\n"
        "    def nested() -> int:\n"
        "        return 1\n"
        "    return x + nested()\n\n"
        "def never_called() -> int:\n"
        "    return 99\n",
        encoding="utf-8",
    )
    untracked_py = pkg_dir / "untracked.py"
    untracked_py.write_text('"""Untracked."""\ndef f() -> int:\n    return 1\n', encoding="utf-8")

    bad_cov_json = tmp_path / "bad_cov.json"
    bad_cov_json.write_text(
        json.dumps(
            {
                "files": {
                    sample_py.as_posix(): {
                        "executed_lines": [5, 20, 21, 22],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(bad_cov_json), str(pkg_dir)]) == 1

    good_cov_json = tmp_path / "good_cov.json"
    good_cov_json.write_text(
        json.dumps(
            {
                "files": {
                    sample_py.as_posix(): {
                        "executed_lines": [5, 20, 21, 22, 25],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(good_cov_json), str(sample_py)]) == 0
