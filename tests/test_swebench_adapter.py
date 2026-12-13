"""SWE-bench adapter: dataset loading, leak-free repo prep, patch extraction, unattended runs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentic_swe.config import AppConfig
from agentic_swe.core.state import ApprovalDecision
from agentic_swe.eval import bench_test_runner
from agentic_swe.eval.swebench import (
    BenchConfig,
    SWEBenchInstance,
    SWEBenchRunner,
    _auto_approve_plan,
    _auto_reject,
    bench_pipeline_config,
    build_goal,
    build_report,
    extract_patch,
    force_single_model,
    load_instances,
    prepare_repo,
    python_version_for,
)

ROOT = Path(__file__).resolve().parents[1]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _row(iid: str, **extra: Any) -> dict[str, Any]:
    return {
        "instance_id": iid,
        "repo": "owner/proj",
        "base_commit": "abc",
        "version": "1.0",
        "problem_statement": f"bug {iid}",
        "hints_text": "hint",
        "FAIL_TO_PASS": '["secret"]',
        "test_patch": "diff --git secret",
        **extra,
    }


def test_load_instances_pages_caches_and_hides_grading_fields(tmp_path: Path) -> None:
    calls: list[int] = []

    def fetch(name: str, offset: int, length: int) -> dict[str, Any]:
        calls.append(offset)
        rows = [_row(f"i{n}") for n in range(offset, min(offset + 2, 3))]
        return {"rows": [{"row": r} for r in rows], "num_rows_total": 3}

    got = load_instances("verified", cache_dir=tmp_path, fetch=fetch)
    assert [i.instance_id for i in got] == ["i0", "i1", "i2"] and calls == [0, 2]
    assert not hasattr(got[0], "test_patch") and "FAIL_TO_PASS" not in got[0].model_dump()
    # Second load comes from the cache; ids/limit select in the given order.
    again = load_instances("verified", cache_dir=tmp_path, ids=["i2", "i0"], fetch=None)
    assert [i.instance_id for i in again] == ["i2", "i0"]
    with pytest.raises(KeyError):
        load_instances("verified", cache_dir=tmp_path, ids=["nope"])
    local = tmp_path / "subset.jsonl"
    local.write_text(json.dumps(_row("x")) + "\n", encoding="utf-8")
    assert load_instances(str(local), cache_dir=tmp_path)[0].instance_id == "x"


def _upstream(tmp_path: Path) -> tuple[Path, str]:
    up = tmp_path / "upstream"
    (up / "pkg").mkdir(parents=True)
    (up / "tests").mkdir()
    (up / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (up / "pkg" / "core.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (up / "tests" / "test_core.py").write_text("def test_f():\n    pass\n", encoding="utf-8")
    _git(up, "init", "-q")
    _git(up, "config", "user.email", "u@u")
    _git(up, "config", "user.name", "u")
    _git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(up, "add", "-A")
    _git(up, "commit", "-qm", "base")
    base = _git(up, "rev-parse", "HEAD")
    (up / "pkg" / "core.py").write_text(
        "def f():\n    return 2  # the real fix\n", encoding="utf-8"
    )
    _git(up, "commit", "-qam", "fix")
    return up, base


def test_prepare_repo_has_no_upstream_history_and_patch_excludes_tests(tmp_path: Path) -> None:
    up, base = _upstream(tmp_path)
    inst = SWEBenchInstance(
        instance_id="o__p-1", repo="owner/proj", base_commit=base, problem_statement="bug"
    )
    repo = tmp_path / "work" / "repo"
    sha = prepare_repo(inst, repo, remote_url=str(up))
    assert _git(repo, "rev-list", "--count", "HEAD") == "1"
    assert _git(repo, "remote") == ""
    assert "return 1" in (repo / "pkg" / "core.py").read_text(encoding="utf-8")
    assert "real fix" not in _git(repo, "log", "--all", "-p")

    (repo / "pkg" / "core.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    (repo / "tests" / "test_new.py").write_text("def test_g():\n    pass\n", encoding="utf-8")
    (repo / ".agent_logs").mkdir()
    (repo / ".agent_logs" / "x.log").write_text("noise", encoding="utf-8")
    patch, product, tests = extract_patch(repo, sha)
    assert product == ["pkg/core.py"] and tests == ["tests/test_new.py"]
    assert "+    return 3" in patch and "test_new" not in patch and patch.endswith("\n")


def test_bench_test_runner_selects_changed_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up, _ = _upstream(tmp_path)
    monkeypatch.chdir(up)
    base = _git(up, "rev-parse", "HEAD")
    assert bench_test_runner.changed_test_files(base) == []
    (up / "tests" / "test_core.py").write_text("def test_f():\n    assert 1\n", encoding="utf-8")
    (up / "tests" / "conftest.py").write_text("", encoding="utf-8")
    (up / "pkg" / "tests").mkdir()
    (up / "pkg" / "tests" / "test_inline.py").write_text("", encoding="utf-8")
    assert sorted(bench_test_runner.changed_test_files(base)) == [
        "pkg/tests/test_inline.py",
        "tests/test_core.py",
    ]
    assert bench_test_runner.django_label("tests/queries/test_q.py") == "queries.test_q"


def test_benchmark_mode_never_waits_for_a_human() -> None:
    assert _auto_approve_plan(object()) == ApprovalDecision(
        decision="approved", note="benchmark mode", decided_by="bench"
    )
    assert _auto_reject(object(), object()).decision == "rejected"
    cfg = bench_pipeline_config(BenchConfig(out_dir=Path(".")), gate_test_command="run")
    assert not cfg.require_plan_approval and not cfg.auto_install_declared_deps
    assert not cfg.enable_critic_review and not cfg.review_delivery
    assert cfg.gate.test_command == "run" and not cfg.gate.preflight_environment
    assert not cfg.gate.use_project_checks


def test_goal_and_python_versions() -> None:
    inst = SWEBenchInstance(
        instance_id="a",
        repo="django/django",
        base_commit="x",
        problem_statement="Crash in ORM",
        hints_text="look at query.py",
    )
    assert "Crash in ORM" in build_goal(inst, include_hints=False)
    assert "query.py" not in build_goal(inst, include_hints=False)
    assert "query.py" in build_goal(inst, include_hints=True)
    assert python_version_for("django/django", "3.0") == "3.6"
    assert python_version_for("django/django", "4.1") == "3.9"
    assert python_version_for("django/django", "5.0") == "3.11"
    assert python_version_for("sympy/sympy", "1.12") == "3.9"


def test_force_single_model_rewrites_every_role() -> None:
    app = AppConfig.load(project_root=ROOT)
    alias = next(iter(app.registry.models))
    force_single_model(app, alias)
    assert all(r.primary == alias and r.fallbacks == [] for r in app.registry.roles.values())
    with pytest.raises(KeyError):
        force_single_model(app, "no-such-model")


def test_runner_records_failures_and_resumes(tmp_path: Path) -> None:
    up, base = _upstream(tmp_path)
    inst = SWEBenchInstance(
        instance_id="o__p-1", repo="owner/proj", base_commit=base, problem_statement="bug"
    )

    def broken_router(_app: AppConfig, _tracker: object) -> Any:
        raise RuntimeError("no provider configured")

    cfg = BenchConfig(out_dir=tmp_path / "out", setup_env=False)
    runner = SWEBenchRunner(
        cfg,
        app_config=AppConfig.load(project_root=ROOT),
        router_factory=broken_router,
        repo_preparer=lambda i, repo: prepare_repo(i, repo, remote_url=str(up)),
    )
    logs: list[str] = []
    runner.run([inst], log=logs.append)
    metrics = [json.loads(x) for x in runner.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert metrics[0]["status"] == "error" and "no provider" in metrics[0]["error"]
    pred = json.loads(runner.predictions_path.read_text(encoding="utf-8"))
    assert pred == {
        "instance_id": "o__p-1",
        "model_name_or_path": "agentic-swe__roster",
        "model_patch": "",
    }
    runner.run([inst], log=logs.append)
    assert any("already done" in line for line in logs)
    assert len(runner.metrics_path.read_text(encoding="utf-8").splitlines()) == 1

    results = tmp_path / "results.json"
    results.write_text(json.dumps({"resolved_ids": []}), encoding="utf-8")
    report = build_report(cfg.out_dir.resolve(), results_path=results, dataset_size=500)
    assert "Resolved: 0/1" in report and "0/500" in report


def test_snapshots_recover_product_patch_after_rollback(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from agentic_swe.eval.swebench import PatchSnapshots

    up, base = _upstream(tmp_path)
    inst = SWEBenchInstance(
        instance_id="o__p-1", repo="owner/proj", base_commit=base, problem_statement="bug"
    )
    repo = tmp_path / "repo"
    sha = prepare_repo(inst, repo, remote_url=str(up))
    snaps = PatchSnapshots(repo, sha)
    (repo / "pkg" / "core.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    snaps(SimpleNamespace(event_type="COST_TICK"))
    assert snaps.latest is None
    snaps(SimpleNamespace(event_type="INTEGRATION_GATE_FAILED"))
    assert snaps.latest is not None and snaps.latest_green is None
    # The snapshot must not leave anything staged in the pipeline's own index.
    assert _git(repo, "diff", "--cached", "--name-only") == ""
    _git(repo, "checkout", "--", ".")  # the pipeline's rollback
    assert extract_patch(repo, sha)[0] == ""
    assert "+    return 3" in snaps.latest[0] and snaps.latest[1] == ["pkg/core.py"]


def test_runner_fails_instead_of_passing_vacuously(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up, _ = _upstream(tmp_path)
    monkeypatch.chdir(up)
    base = _git(up, "rev-parse", "HEAD")
    assert bench_test_runner.main(["--base", base, "--runner", "pytest"]) == 1
    (up / "pkg" / "tests").mkdir()
    (up / "pkg" / "tests" / "test_inline.py").write_text("", encoding="utf-8")
    # Django labels must come from tests/<app>/; an inline test file does not count.
    assert bench_test_runner.main(["--base", base, "--runner", "django"]) == 1


def test_benchmark_mode_lets_the_gate_outrank_tester_environment_errors() -> None:
    cfg = bench_pipeline_config(BenchConfig(out_dir=Path(".")), gate_test_command="run")
    assert cfg.gate_overrides_tester_environment
    from agentic_swe.orchestrator.pipeline import PipelineConfig

    assert not PipelineConfig().gate_overrides_tester_environment
