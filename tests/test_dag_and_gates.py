"""Tests for deterministic DAG hard validation and IntegrationGate checks."""

from __future__ import annotations

from pathlib import Path

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.core.state import ContextRefs, FileSliceRef
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.validators import validate_task_dag


def test_dag_validator_topological_order_and_upstream_reuse(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "existing.py").write_text("def base():\n    return 1\n", encoding="utf-8")

    plan = ArchitectPlan(
        summary="Valid diamond DAG",
        nodes=[
            TaskNodeSpec(
                id="n_merge",
                title="Merge",
                description="Combine",
                depends_on=["n_left", "n_right"],
                target_files=["src/merge.py"],
                test_files=["tests/test_merge.py"],
                must_reuse=["src/left.py::left_fn", "src/existing.py::base"],
            ),
            TaskNodeSpec(
                id="n_left",
                title="Left",
                description="Left branch",
                depends_on=["n_root"],
                target_files=["src/left.py"],
                test_files=["tests/test_left.py"],
            ),
            TaskNodeSpec(
                id="n_right",
                title="Right",
                description="Right branch",
                depends_on=["n_root"],
                target_files=["src/right.py"],
                test_files=["tests/test_right.py"],
            ),
            TaskNodeSpec(
                id="n_root",
                title="Root",
                description="Root module",
                target_files=["src/root.py"],
                test_files=["tests/test_root.py"],
            ),
        ],
    )

    res = validate_task_dag(plan, workspace_root=tmp_path)
    assert res.valid is True, res.errors
    assert res.execution_order[0] == "n_root"
    assert res.execution_order[-1] == "n_merge"
    assert set(res.execution_order[1:3]) == {"n_left", "n_right"}


def test_dag_validator_rejects_cycles_conflicts_boundaries_and_missing_files(
    tmp_path: Path,
) -> None:
    # 1. Cycle detection
    cyclic = ArchitectPlan(
        summary="Cycle",
        nodes=[
            TaskNodeSpec(
                id="a", title="A", description="A", depends_on=["b"], target_files=["src/a.py"]
            ),
            TaskNodeSpec(
                id="b", title="B", description="B", depends_on=["a"], target_files=["src/b.py"]
            ),
        ],
    )
    res_cyc = validate_task_dag(cyclic)
    assert not res_cyc.valid
    assert any("Cycle detected" in e for e in res_cyc.errors)

    # 2. Dependency conflict: unordered siblings sharing target_file
    conflict = ArchitectPlan(
        summary="Overlap",
        nodes=[
            TaskNodeSpec(id="n1", title="N1", description="N1", target_files=["src/shared.py"]),
            TaskNodeSpec(id="n2", title="N2", description="N2", target_files=["src/shared.py"]),
        ],
    )
    res_conf = validate_task_dag(conflict)
    assert not res_conf.valid
    assert any("Dependency conflict" in e for e in res_conf.errors)

    # 3. Role boundary violations, traversal, denylist, and missing reuse/file_slice files
    bad_paths = ArchitectPlan(
        summary="Bad paths",
        nodes=[
            TaskNodeSpec(
                id="n_bad",
                title="Bad",
                description="Bad",
                target_files=["tests/cheat.py", "../escape.py", ".env"],
                test_files=["src/not_a_test.py"],
                must_reuse=["src/ghost.py::missing_fn"],
                context_refs=ContextRefs(
                    file_slices=[
                        FileSliceRef(path="src/missing_slice.py", start_line=1, end_line=10)
                    ]
                ),
            )
        ],
    )
    res_bad = validate_task_dag(bad_paths, workspace_root=tmp_path)
    assert not res_bad.valid
    joined = "\n".join(res_bad.errors)
    assert "Coder write boundary" in joined
    assert "Path traversal" in joined
    assert "denylist" in joined
    assert "Tester write boundary" in joined
    assert "missing reuse file" in joined
    assert "missing file 'src/missing_slice.py'" in joined


def test_integration_gate_catches_syntax_error_and_runs_real_pytest(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b)\n    return a + b\n", encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    gate = IntegrationGate(tmp_path, config=IntegrationGateConfig(check_python_ast=True))

    # 1. Deterministic AST syntax error caught immediately
    r_syn = gate.verify()
    assert not r_syn.passed
    assert r_syn.checks[0].name == "python_ast"
    assert "SyntaxError" in r_syn.combined_failure_output

    # 2. Valid syntax but buggy logic -> pytest fails deterministically
    (tmp_path / "src" / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n", encoding="utf-8"
    )
    r_fail = gate.verify()
    assert not r_fail.passed
    assert r_fail.failed_test_count == 1
    assert (
        "assert -1 == 5" in r_fail.combined_failure_output
        or "FAILED" in r_fail.combined_failure_output
    )

    # 3. Fixed logic -> AST + pytest pass cleanly
    (tmp_path / "src" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    r_ok = gate.verify()
    assert r_ok.passed is True
    assert r_ok.passed_test_count == 1
    assert r_ok.failed_test_count == 0
