"""EvalHarness runner executing GoldenTask suites with held-out grading tests (Phase 4)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.eval.models import EvalSummaryReport, GoldenTask, TaskEvalResult
from agentic_swe.eval.replay import EventReplayAnalyzer
from agentic_swe.orchestrator.gates import (
    GateCheckResult,
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.tools.scrubber import build_safe_shell_env, win_subprocess_kwargs

TaskRouterFactory = Callable[[GoldenTask, CostTracker], LLMRouter]


def _seed_git_workspace(repo_dir: Path, setup_files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "tests").mkdir(exist_ok=True)
    for rel, content in setup_files.items():
        target = (repo_dir / rel).resolve()
        if not target.is_relative_to(repo_dir.resolve()):
            raise ValueError(f"Unsafe setup_files path: '{rel}'")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    env = build_safe_shell_env()
    win_kw = {"stdin": subprocess.DEVNULL, **win_subprocess_kwargs()}
    subprocess.run(
        ["git", "init"], cwd=str(repo_dir), env=env, check=True, capture_output=True, **win_kw
    )
    subprocess.run(
        ["git", "config", "user.name", "EvalHarness"],
        cwd=str(repo_dir),
        env=env,
        check=True,
        capture_output=True,
        **win_kw,
    )
    subprocess.run(
        ["git", "config", "user.email", "eval@local"],
        cwd=str(repo_dir),
        env=env,
        check=True,
        capture_output=True,
        **win_kw,
    )
    subprocess.run(
        ["git", "add", "-A"], cwd=str(repo_dir), env=env, check=True, capture_output=True, **win_kw
    )
    subprocess.run(
        ["git", "commit", "--allow-empty", "-m", "eval task baseline"],
        cwd=str(repo_dir),
        env=env,
        check=True,
        capture_output=True,
        **win_kw,
    )


def _grade_copy(repo: Path, run_dir: Path, eval_tests: dict[str, str]) -> IntegrationGateReport:
    """Grade against an independent pytest root, outside the candidate's collection rules."""
    with tempfile.TemporaryDirectory(dir=repo.parent, prefix="grade_") as tmp:
        grading_repo = Path(tmp) / "candidate"
        held_out = Path(tmp).resolve() / "held_out"
        required: list[str] = []
        for rel, content in eval_tests.items():
            target = (held_out / rel).resolve()
            if not target.is_relative_to(held_out):
                raise ValueError(f"Unsafe eval_tests path: '{rel}'")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            # conftest.py, package initializers and fixture data are supporting inputs.
            if target.match("test_*.py") or target.match("*_test.py"):
                required.append(target.relative_to(held_out).as_posix())
        if not required:
            reason = "Golden task needs a held-out test_*.py or *_test.py file."
            return IntegrationGateReport(
                passed=False,
                failure_origin="test",
                checks=[GateCheckResult(name="independent_acceptance", passed=False, error=reason)],
                combined_failure_output=reason,
            )

        shutil.copytree(
            repo,
            grading_repo,
            dirs_exist_ok=True,
            symlinks=True,
            ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".agent_logs", ".venv", "venv"
            ),
        )
        return IntegrationGate(
            grading_repo,
            config=IntegrationGateConfig(
                check_python_ast=True,
                # A task may supply only held-out tests. Every held-out module must run.
                require_tests=False,
                acceptance_test_dir=str(held_out),
                required_acceptance_files=required,
            ),
            log_dir=run_dir / "eval_logs",
            venv_path=next((repo / v for v in (".venv", "venv") if (repo / v).is_dir()), None),
        ).verify()


class EvalHarness:
    """Runs GoldenTask suites in isolated Git sandboxes and grades held-out Pass@1 metrics."""

    def __init__(
        self,
        *,
        router_factory: TaskRouterFactory,
        pipeline_mode: Literal["serial", "parallel"] = "serial",
        pipeline_config: PipelineConfig | ParallelPipelineConfig | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.router_factory = router_factory
        self.pipeline_mode = pipeline_mode
        self.pipeline_config = pipeline_config
        self.output_dir = Path(output_dir).resolve() if output_dir is not None else None

    def run_task(self, task: GoldenTask, *, work_base: Path) -> TaskEvalResult:
        """Execute a single GoldenTask end-to-end and grade against hidden eval_tests."""
        t0 = time.perf_counter()
        # A label or task ID can recur across suites, retries and simultaneous runs.
        work_base.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", task.task_id)[:40]
        attempt = Path(tempfile.mkdtemp(dir=work_base, prefix=f"eval_{slug}_")).resolve()
        repo_dir = attempt / "repo"
        run_dir = attempt / "run_artifacts"
        run_dir.mkdir()

        _seed_git_workspace(repo_dir, task.setup_files)

        tracker = CostTracker(run_id=attempt.name, budget_usd=task.budget_usd)
        router = self.router_factory(task, tracker)

        if self.pipeline_mode == "parallel":
            cfg_p3 = (
                self.pipeline_config.model_copy(update={"max_fix_rounds": task.max_fix_rounds})
                if isinstance(self.pipeline_config, ParallelPipelineConfig)
                else ParallelPipelineConfig(
                    max_fix_rounds=task.max_fix_rounds,
                    enable_critic_review=False,
                    enable_librarian=False,
                )
            )
            pipeline: SerialPipeline = ParallelDAGPipeline(
                workspace_root=repo_dir,
                router=router,
                config=cfg_p3,
                run_dir=run_dir,
            )
        else:
            cfg_p2 = (
                self.pipeline_config.model_copy(update={"max_fix_rounds": task.max_fix_rounds})
                if self.pipeline_config is not None
                else PipelineConfig(max_fix_rounds=task.max_fix_rounds)
            )
            pipeline = SerialPipeline(
                workspace_root=repo_dir,
                router=router,
                config=cfg_p2,
                run_dir=run_dir,
            )

        res = pipeline.run(task.goal, run_id=attempt.name)
        gate_report = _grade_copy(repo_dir, run_dir, task.eval_tests)
        passed = (res.status == "completed") and gate_report.passed

        replay = EventReplayAnalyzer.replay_file(res.events_path)
        total_rounds = sum(n.fix_rounds for n in res.state.nodes.values())
        cost_summary = tracker.summary()

        # Estimate tool errors from tool_traces + audit violations + failed gate checks recorded
        tool_calls = max(replay.tool_calls_reported, len(res.state.nodes))
        tool_errors = (
            replay.tool_errors_reported
            + replay.audit_violations
            + sum(1 for n in res.state.nodes.values() for _ in n.failure_history)
        )
        tool_err_rate = round(min(1.0, tool_errors / max(1, tool_calls)), 4)

        failure_reason: str | None = None
        if not passed:
            if res.status != "completed":
                failure_reason = res.message or f"Pipeline ended with status={res.status}"
            else:
                failure_reason = (
                    gate_report.combined_failure_output[:600] or "Hidden eval tests failed."
                )

        return TaskEvalResult(
            task_id=task.task_id,
            title=task.title,
            passed=passed,
            pipeline_status=res.status,
            eval_gate_passed=gate_report.passed,
            rounds=total_rounds,
            llm_calls=int(cost_summary.get("calls", replay.llm_calls)),
            tool_calls=replay.tool_calls_reported,
            tool_errors=tool_errors,
            tool_error_rate=tool_err_rate,
            truncation_count=replay.truncation_count,
            redundant_read_count=replay.redundant_read_count,
            circuit_breaker_tripped=replay.circuit_breaker_trips > 0,
            replan_count=res.state.replan_count,
            audit_violations=replay.audit_violations,
            cost_usd=float(cost_summary.get("total_cost_usd", replay.total_cost_usd)),
            cache_hit_rate=float(cost_summary.get("cache_hit_rate", replay.cache_hit_rate)),
            duration_sec=round(time.perf_counter() - t0, 3),
            events_path=res.events_path,
            error_fingerprints=list(replay.error_fingerprints.keys()),
            failure_reason=failure_reason,
        )

    def run_suite(
        self,
        tasks: list[GoldenTask],
        *,
        suite_name: str = "golden_default",
        run_label: str = "v1.0",
    ) -> EvalSummaryReport:
        """Run all GoldenTasks and emit an aggregated EvalSummaryReport."""
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            work_base = self.output_dir / "workspaces"
            work_base.mkdir(parents=True, exist_ok=True)
            results = [self.run_task(t, work_base=work_base) for t in tasks]
        else:
            with tempfile.TemporaryDirectory(prefix="agentic_swe_eval_") as tmp:
                results = [self.run_task(t, work_base=Path(tmp)) for t in tasks]

        n = len(results)
        passed_cnt = sum(1 for r in results if r.passed)
        total_cost = round(sum(r.cost_usd for r in results), 6)
        tripped_cnt = sum(1 for r in results if r.circuit_breaker_tripped)
        fp_counter: Counter[str] = Counter()
        for r in results:
            fp_counter.update(r.error_fingerprints)

        report = EvalSummaryReport(
            suite_name=suite_name,
            run_label=run_label,
            total_tasks=n,
            passed_tasks=passed_cnt,
            pass_at_1=round(passed_cnt / n, 4) if n > 0 else 0.0,
            avg_rounds=round(sum(r.rounds for r in results) / n, 3) if n > 0 else 0.0,
            avg_llm_calls=round(sum(r.llm_calls for r in results) / n, 3) if n > 0 else 0.0,
            avg_cost_usd=round(total_cost / n, 6) if n > 0 else 0.0,
            total_cost_usd=total_cost,
            cost_per_pass_usd=round(total_cost / passed_cnt, 6) if passed_cnt > 0 else None,
            circuit_breaker_rate=round(tripped_cnt / n, 4) if n > 0 else 0.0,
            tool_error_rate=round(sum(r.tool_error_rate for r in results) / n, 4) if n > 0 else 0.0,
            total_truncations=sum(r.truncation_count for r in results),
            total_redundant_reads=sum(r.redundant_read_count for r in results),
            avg_cache_hit_rate=round(sum(r.cache_hit_rate for r in results) / n, 4)
            if n > 0
            else 0.0,
            top_error_fingerprints=dict(fp_counter.most_common(10)),
            results=results,
        )

        if self.output_dir is not None:
            (self.output_dir / "eval_report.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
            (self.output_dir / "eval_report.md").write_text(report.to_markdown(), encoding="utf-8")

        return report
