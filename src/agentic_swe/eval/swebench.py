"""SWE-bench adapter: run the multi-agent pipeline unattended on SWE-bench instances.

For every instance it:
1. materialises the repository at ``base_commit`` as a fresh single-commit Git repo (no upstream
   history or remote, so the agents cannot look up the real fix);
2. best-effort provisions a virtualenv for the agents' own test runs (``uv``);
3. runs ``ParallelDAGPipeline`` in *benchmark mode*: no human waits (plans auto-approved, test
   amendments and undeclared dependencies auto-rejected), a hard per-instance budget, gate
   checks limited to changed and explicitly required tests, and no network for agent shells (blocked
   attempts are audited);
4. writes the product-code diff to ``predictions.jsonl`` in the official format (preferring a
   gate-green version over a later unverified one), plus per-instance metrics (cost, calls,
   duration, status, blocked network attempts) to ``metrics.jsonl``.

Grading is NOT done here. ``predictions.jsonl`` is graded by the official SWE-bench harness
(Docker, Linux/WSL) or the SWE-bench cloud evaluator ``sb-cli``. Hidden tests
(FAIL_TO_PASS / PASS_TO_PASS / test_patch) are never shown to the agents.

CLI::

    python -m agentic_swe.eval.swebench run --dataset verified --limit 5 --out D:/bench/run1
    python -m agentic_swe.eval.swebench report --out D:/bench/run1 [--results sb_report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from agentic_swe.config import AppConfig, RoleRouteConfig
from agentic_swe.core.cost_tracker import BudgetExceededError, CostTracker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ApprovalDecision
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.scrubber import win_subprocess_kwargs

DATASETS = {
    "verified": "princeton-nlp/SWE-bench_Verified",
    "lite": "princeton-nlp/SWE-bench_Lite",
    "full": "princeton-nlp/SWE-bench",
}
SB_CLI_DATASET = {"verified": "swe-bench_verified", "lite": "swe-bench_lite"}
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_RUNNER_SCRIPT = Path(__file__).with_name("bench_test_runner.py")
_ARTIFACT_EXCLUDES = (
    ".agent_logs/",
    ".agent_swe/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "*.egg-info/",
)


class SWEBenchInstance(BaseModel):
    """The fields an agent may see. Hidden-test fields are deliberately not modelled."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    version: str = ""
    hints_text: str = ""


class BenchConfig(BaseModel):
    """Benchmark-mode knobs. Defaults target roughly $1 per instance."""

    out_dir: Path
    dataset: str = "verified"
    model: str | None = None  # force every role onto one model alias (fair baseline comparison)
    label: str = "agentic-swe"
    budget_usd: float = Field(default=1.0, gt=0.0)
    max_fix_rounds: int = Field(default=3, ge=1)
    max_replans: int = Field(default=1, ge=0)
    critic: bool = False
    setup_env: bool = True
    include_hints: bool = False  # SWE-bench convention: hints are off for leaderboard runs
    shell_timeout_sec: float = Field(default=300.0, gt=0.0)
    gate_timeout_sec: float = Field(default=900.0, gt=0.0)


class InstanceResult(BaseModel):
    instance_id: str
    status: str  # pipeline status, "error" or "budget_exceeded"
    patch_files: list[str] = Field(default_factory=list)
    # final: diff left at the end; green/snapshot: recovered after the pipeline rolled back.
    patch_source: str = "none"
    patch_lines: int = 0
    test_files_written: list[str] = Field(default_factory=list)
    env_ok: bool = False
    env_note: str = ""
    cost_usd: float = 0.0
    llm_calls: int = 0
    duration_sec: float = 0.0
    # Network commands the agents tried and the executor blocked (benchmark integrity evidence).
    network_blocked: int = 0
    network_commands: list[str] = Field(default_factory=list)
    error: str | None = None


# --- dataset -------------------------------------------------------------------------------


def _instance_from_row(row: dict[str, Any]) -> SWEBenchInstance:
    return SWEBenchInstance.model_validate(
        {k: row.get(k) or "" for k in SWEBenchInstance.model_fields}
    )


def load_instances(
    dataset: str,
    *,
    cache_dir: Path,
    ids: Iterable[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    fetch: Callable[[str, int, int], dict[str, Any]] | None = None,
) -> list[SWEBenchInstance]:
    """Load instances from a local .json/.jsonl file or a known dataset alias (cached)."""
    path = Path(dataset)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        rows = (
            json.loads(text)
            if path.suffix == ".json"
            else [json.loads(line) for line in text.splitlines() if line.strip()]
        )
    else:
        name = DATASETS.get(dataset, dataset)
        cache = cache_dir / f"{name.replace('/', '__')}.jsonl"
        if cache.is_file():
            rows = [
                json.loads(line)
                for line in cache.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            rows = _download_rows(name, fetch=fetch)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    instances = [_instance_from_row(r) for r in rows]
    if ids:
        wanted = list(dict.fromkeys(ids))
        by_id = {i.instance_id: i for i in instances}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise KeyError(f"Unknown instance ids: {missing}")
        instances = [by_id[i] for i in wanted]
    instances = instances[offset:]
    return instances[:limit] if limit is not None else instances


def _download_rows(
    name: str, *, fetch: Callable[[str, int, int], dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    def default_fetch(dataset: str, offset: int, length: int) -> dict[str, Any]:
        resp = httpx.get(
            _HF_ROWS_URL,
            params={
                "dataset": dataset,
                "config": "default",
                "split": "test",
                "offset": offset,
                "length": length,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()

    get = fetch or default_fetch
    rows: list[dict[str, Any]] = []
    while True:
        page = get(name, len(rows), 100)
        batch = [r["row"] for r in page.get("rows", [])]
        rows.extend(batch)
        if not batch or len(rows) >= int(page.get("num_rows_total", 0)):
            return rows


# --- workspace -----------------------------------------------------------------------------


def _git(
    args: list[str], cwd: Path, *, timeout: float = 900, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        stdin=subprocess.DEVNULL,
        env={**os.environ, **env} if env else None,
        **win_subprocess_kwargs(),
    )


def _git_ok(
    args: list[str], cwd: Path, *, timeout: float = 900, env: dict[str, str] | None = None
) -> str:
    proc = _git(args, cwd, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()[-800:]}")
    return proc.stdout


def prepare_repo(
    instance: SWEBenchInstance, repo_dir: Path, *, remote_url: str | None = None
) -> str:
    """Check out ``base_commit`` and re-root it as a one-commit repo; return that commit SHA."""
    if repo_dir.exists():
        shutil.rmtree(repo_dir, onerror=_force_remove)
    repo_dir.mkdir(parents=True)
    url = remote_url or f"https://github.com/{instance.repo}.git"
    _git_ok(["init", "-q"], repo_dir)
    _git_ok(["fetch", "-q", "--depth", "1", url, instance.base_commit], repo_dir, timeout=1800)
    _git_ok(["checkout", "-q", "FETCH_HEAD"], repo_dir)
    # Drop upstream history and remote entirely: the agents must not find the real fix.
    shutil.rmtree(repo_dir / ".git", onerror=_force_remove)
    _git_ok(["init", "-q"], repo_dir)
    for key, value in (
        ("user.name", "AgenticSWE Bench"),
        ("user.email", "bench@local"),
        ("core.autocrlf", "false"),
        ("core.longpaths", "true"),
    ):
        _git_ok(["config", key, value], repo_dir)
    exclude = repo_dir / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    exclude.write_text("\n".join(_ARTIFACT_EXCLUDES) + "\n", encoding="utf-8")
    _git_ok(["add", "-A"], repo_dir)
    _git_ok(["commit", "-q", "--no-verify", "-m", f"base {instance.base_commit[:12]}"], repo_dir)
    return _git_ok(["rev-parse", "HEAD"], repo_dir).strip()


def _force_remove(func: Callable[[str], Any], path: str, _exc: object) -> None:
    os.chmod(path, 0o700)  # Git marks pack files read-only on Windows
    func(path)


def extract_patch(repo_dir: Path, base_sha: str) -> tuple[str, list[str], list[str]]:
    """Return (product-code patch, product files, test files) relative to ``base_sha``.

    Test files are left out of the submission: the official harness applies the hidden
    ``test_patch`` on top, and agent edits to the same test files would make it fail to apply.
    """
    # A private index: snapshots taken mid-run must not disturb the pipeline's own index.
    index = repo_dir / ".git" / "bench_snapshot.index"
    index.unlink(missing_ok=True)
    env = {"GIT_INDEX_FILE": str(index)}
    try:
        _git_ok(["read-tree", base_sha], repo_dir, env=env)
        _git_ok(["add", "-A"], repo_dir, env=env)
        changed = [
            p
            for p in _git_ok(
                ["diff", "--cached", "--name-only", base_sha], repo_dir, env=env
            ).splitlines()
            if p.strip()
        ]
        layout = ProjectLayout.detect(repo_dir)
        tests = [p for p in changed if layout.is_test(p)]
        product = [p for p in changed if p not in tests]
        if not product:
            return "", [], tests
        patch = _git_ok(
            ["diff", "--cached", "--no-color", "--no-ext-diff", base_sha, "--", *product],
            repo_dir,
            env=env,
        )
    finally:
        index.unlink(missing_ok=True)
    if patch and not patch.endswith("\n"):
        patch += "\n"
    return patch, product, tests


# Moments when the Coder's work is on disk. The pipeline rolls the workspace back when a node
# fails, but for SWE-bench the last product change is still the best available submission.
_SNAPSHOT_EVENTS = frozenset(
    {"CODER_FINISHED", "INTEGRATION_GATE_PASSED", "INTEGRATION_GATE_FAILED", "TESTER_FINISHED"}
)


class PatchSnapshots:
    """Event listener keeping the latest non-empty product diff (and the latest gate-green one)."""

    def __init__(self, repo_dir: Path, base_sha: str) -> None:
        self.repo_dir, self.base_sha = repo_dir, base_sha
        self.latest: tuple[str, list[str]] | None = None
        self.latest_green: tuple[str, list[str]] | None = None

    def __call__(self, event: Any) -> None:
        kind = getattr(event, "event_type", "")
        if kind not in _SNAPSHOT_EVENTS:
            return
        try:
            patch, files, _ = extract_patch(self.repo_dir, self.base_sha)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            return
        if patch:
            self.latest = (patch, files)
            if kind == "INTEGRATION_GATE_PASSED":
                self.latest_green = (patch, files)


def network_attempts(run_dir: Path) -> tuple[int, list[str]]:
    """Blocked network commands recorded by the agents' executors during one instance."""
    commands: list[str] = []
    for audit in sorted(run_dir.rglob("network_audit.jsonl")):
        try:
            for line in audit.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    commands.append(f"[{entry.get('role', '?')}] {entry.get('command', '')}")
        except (OSError, ValueError):
            commands.append(f"[unreadable audit] {audit}")
    return len(commands), commands[:20]


def choose_submission(
    *,
    status: str,
    final: tuple[str, list[str]],
    snapshots: PatchSnapshots,
) -> tuple[str, list[str], str]:
    """Pick the diff to submit: (patch, files, source).

    * completed: the final diff, which the run itself verified;
    * otherwise, a gate-green diff beats a different final one: the run kept going after green
      (e.g. the Tester sent it back to the Coder) and stopped on a version its own tests reject;
    * otherwise the final diff, else the latest snapshot taken before a rollback.
    """
    patch, files = final
    green = snapshots.latest_green
    if status != "completed" and patch and green is not None and green[0] and green[0] != patch:
        return green[0], green[1], "green_over_final"
    if patch:
        return patch, files, "final"
    recovered = green or snapshots.latest
    if recovered is not None:
        return recovered[0], recovered[1], "green" if recovered is green else "snapshot"
    return "", [], "none"


# --- environment ---------------------------------------------------------------------------


def python_version_for(repo: str, version: str) -> str:
    """Interpreter the upstream project supported at that release (SWE-bench env specs)."""

    def ver(v: str) -> tuple[int, ...]:
        try:
            return tuple(int(x) for x in v.split("."))
        except ValueError:
            return (0,)

    v = ver(version)
    if repo == "django/django":
        return "3.6" if v < (4, 0) else "3.8" if v < (4, 1) else "3.9" if v < (5, 0) else "3.11"
    if repo == "scikit-learn/scikit-learn":
        return "3.6" if v < (1, 0) else "3.9"
    if repo == "matplotlib/matplotlib":
        return "3.11" if v >= (3, 5) else "3.8"
    if repo == "astropy/astropy":
        return "3.6" if v < (4, 2) else "3.9"
    if repo == "pydata/xarray":
        return "3.10"
    if repo == "pallets/flask":
        return "3.11" if v >= (2, 3) else "3.9"
    return "3.9"


_INSTALL_EXTRAS = {"sphinx-doc/sphinx": "[test]", "pytest-dev/pytest": "[testing]"}


def setup_env(instance: SWEBenchInstance, repo_dir: Path, venv_dir: Path) -> tuple[bool, str]:
    """Best-effort venv for the agents' local test runs. Grading never depends on it."""
    uv = shutil.which("uv") or shutil.which("uv", path=str(Path(sys.executable).parent))
    if uv is None:
        return False, "uv not found (pip install uv)"
    want = python_version_for(instance.repo, instance.version)

    def key(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split("."))

    # uv cannot always provide very old interpreters: fall back to the nearest newer one.
    candidates = [want, *[c for c in ("3.8", "3.9", "3.11") if key(c) > key(want)]]
    log: list[str] = []
    # The re-rooted repo has no tags: without this, setuptools-scm projects (pytest, xarray,
    # matplotlib, astropy) install as version 0.1.dev and trip their own `minversion` checks.
    scm_version = ".".join((instance.version.split(".") + ["0", "0"])[:3])
    env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": scm_version}

    def run(cmd: list[str], timeout: float = 1200) -> bool:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            **win_subprocess_kwargs(),
        )
        if proc.returncode != 0:
            log.append(f"$ {' '.join(cmd[:4])} ... -> {proc.stderr.strip()[-400:]}")
        return proc.returncode == 0

    for py in candidates:
        if venv_dir.exists():
            shutil.rmtree(venv_dir, ignore_errors=True)
        if not run([uv, "venv", "-q", "--seed", "--python", py, str(venv_dir)]):
            continue
        exe = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        extra = _INSTALL_EXTRAS.get(instance.repo, "")
        base = [uv, "pip", "install", "-q", "--python", str(exe)]
        installed = run([*base, "-e", f"{repo_dir}{extra}", "pytest"]) or (
            bool(extra) and run([*base, "-e", str(repo_dir), "pytest"])
        )
        if installed:
            return True, f"python {py}" + (" (fallback)" if py != want else "")
    return False, "; ".join(log)[-1500:] or "venv creation failed"


# --- benchmark mode ------------------------------------------------------------------------


def test_instructions(repo: str) -> str:
    """How this project's own suite is run; agents otherwise default to bare pytest."""
    if repo == "django/django":
        return (
            "This is Django: its tests do NOT run under pytest. Run them with "
            "`python tests/runtests.py --settings=test_sqlite --parallel 1 <label>`, where "
            "<label> is the dotted path under tests/ (e.g. `auth_tests.test_validators`). "
            "New tests must be Django TestCase/SimpleTestCase methods in tests/<app>/."
        )
    if repo == "sympy/sympy":
        return (
            "Run tests with `python -m pytest <file>::<test>`; SymPy tests are plain "
            "`test_*` functions in the package's `tests/` directories."
        )
    return "Run tests with `python -m pytest <file>::<test>` (only the files you need)."


def build_goal(instance: SWEBenchInstance, *, include_hints: bool) -> str:
    hints = (
        f"\n\n## Hints from the issue discussion\n{instance.hints_text.strip()}"
        if include_hints and instance.hints_text.strip()
        else ""
    )
    return (
        f"Resolve the following GitHub issue in the `{instance.repo}` repository checked out in "
        "this workspace.\n\n"
        "Requirements:\n"
        "- Fix the root cause in the product code with a minimal, focused change; keep public "
        "behaviour that the issue does not ask to change.\n"
        "- Add a regression test that fails before the fix and passes after it, next to the "
        "project's existing tests for that area.\n"
        "- Never edit or delete an existing test function, method or fixture (not even to add "
        "cases to its data); such edits are rejected automatically. Add NEW test functions or "
        "methods instead, in an existing test module or a new one.\n"
        "- Prefer a single task node unless the fix genuinely spans independent parts.\n"
        f"- {test_instructions(instance.repo)}\n\n"
        f"## Issue\n{instance.problem_statement.strip()}{hints}"
    )


def bench_pipeline_config(
    cfg: BenchConfig, *, gate_test_command: str | None
) -> ParallelPipelineConfig:
    return ParallelPipelineConfig(
        max_fix_rounds=cfg.max_fix_rounds,
        max_replans=cfg.max_replans,
        require_plan_approval=False,
        auto_install_declared_deps=False,
        enable_critic_review=cfg.critic,
        enable_critic_arbitration=cfg.critic,
        review_delivery=cfg.critic,
        enable_parallel_worktrees=False,
        max_parallel_workers=1,
        enable_librarian=False,
        shell_timeout_sec=cfg.shell_timeout_sec,
        deny_network=True,  # no looking up the upstream fix; attempts land in metrics
        gate_overrides_tester_environment=True,
        gate=IntegrationGateConfig(
            test_command=gate_test_command,
            preflight_environment=False,
            use_project_checks=False,
            timeout_sec=cfg.gate_timeout_sec,
        ),
    )


def _auto_approve_plan(_state: object) -> ApprovalDecision:
    return ApprovalDecision(decision="approved", note="benchmark mode", decided_by="bench")


def _auto_reject(_req: object, _state: object) -> ApprovalDecision:
    return ApprovalDecision(
        decision="rejected",
        decided_by="bench",
        note="Benchmark mode has no human reviewer; proceed without it.",
    )


def force_single_model(app: AppConfig, alias: str) -> None:
    if alias not in app.registry.models:
        raise KeyError(f"Unknown model alias '{alias}'. Available: {sorted(app.registry.models)}")
    for role, route in list(app.registry.roles.items()):
        app.registry.roles[role] = RoleRouteConfig(
            primary=alias, fallbacks=[], temperature=route.temperature, max_tokens=route.max_tokens
        )


class SWEBenchRunner:
    def __init__(
        self,
        cfg: BenchConfig,
        *,
        app_config: AppConfig | None = None,
        router_factory: Callable[[AppConfig, CostTracker], LLMRouter] | None = None,
        repo_preparer: Callable[[SWEBenchInstance, Path], str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = cfg.out_dir.resolve()
        self.app = app_config or AppConfig.load()
        if cfg.model:
            # A single-model baseline must not mutate another runner's shared roster.
            self.app = self.app.model_copy(deep=True)
            force_single_model(self.app, cfg.model)
        self.router_factory = router_factory or (
            lambda app, tracker: LLMRouter(registry=app.registry, cost_tracker=tracker)
        )
        self.repo_preparer = repo_preparer or (lambda inst, repo: prepare_repo(inst, repo))
        self.predictions_path = self.out_dir / "predictions.jsonl"
        self.metrics_path = self.out_dir / "metrics.jsonl"

    @property
    def model_name(self) -> str:
        return f"{self.cfg.label}__{self.cfg.model or 'roster'}"

    def _ensure_run_config(self) -> None:
        """Bind the output directory to one benchmark configuration before any side effects."""
        # Alias names alone do not identify provider endpoints, pricing or fallback order.
        # Persist only a digest of routing details. Never resolve or serialize API keys.
        registry = self.app.registry.model_dump(
            mode="json", exclude={"models": {"__all__": {"billing"}}}
        )
        for alias, model in self.app.registry.models.items():
            registry["models"][alias]["base_url"] = model.resolve_base_url()
        config = self.cfg.model_dump(mode="json")
        config["registry_sha256"] = hashlib.sha256(
            json.dumps(registry, sort_keys=True).encode("utf-8")
        ).hexdigest()
        config_path = self.out_dir / "config.json"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                raise ValueError("Invalid SWE-bench config.json. Use a new --out directory.")
            # The output directory may have been moved without changing the experiment.
            changed = sorted(
                key for key in config if key != "out_dir" and previous.get(key) != config[key]
            )
            if changed:
                raise ValueError(
                    f"SWE-bench configuration mismatch ({', '.join(changed)}). "
                    "Use a new --out directory to preserve the existing results."
                )
            return
        if any(
            path.exists()
            for path in (self.metrics_path, self.predictions_path, self.out_dir / "instances")
        ):
            raise ValueError(
                "Existing SWE-bench results have no config.json. Use a new --out directory."
            )
        with config_path.open("x", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)

    def done_ids(self) -> set[str]:
        if not self.metrics_path.is_file():
            return set()
        return {
            json.loads(line)["instance_id"]
            for line in self.metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    def run(self, instances: list[SWEBenchInstance], *, log: Callable[[str], None] = print) -> None:
        self._ensure_run_config()
        done = self.done_ids()
        for idx, inst in enumerate(instances, 1):
            if inst.instance_id in done:
                log(f"[{idx}/{len(instances)}] {inst.instance_id}: already done, skipping")
                continue
            log(f"[{idx}/{len(instances)}] {inst.instance_id}: running")
            res = self.run_instance(inst)
            done.add(inst.instance_id)
            log(
                f"    -> {res.status}, {len(res.patch_files)} file(s) patched, "
                f"${res.cost_usd:.3f}, {res.duration_sec:.0f}s"
                + (f", error: {res.error[:200]}" if res.error else "")
            )

    def run_instance(self, inst: SWEBenchInstance) -> InstanceResult:
        self._ensure_run_config()
        t0 = time.perf_counter()
        inst_dir = self.out_dir / "instances" / inst.instance_id
        repo_dir, run_dir, venv_dir = inst_dir / "repo", inst_dir / "run", inst_dir / "venv"
        run_dir.mkdir(parents=True, exist_ok=True)
        result = InstanceResult(instance_id=inst.instance_id, status="error")
        tracker = CostTracker(run_id=f"bench_{inst.instance_id}", budget_usd=self.cfg.budget_usd)
        patch = ""
        try:
            base_sha = self.repo_preparer(inst, repo_dir)
            if self.cfg.setup_env:
                result.env_ok, result.env_note = setup_env(inst, repo_dir, venv_dir)
            python = (
                venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                if result.env_ok
                else Path(sys.executable)
            )
            runner = "django" if inst.repo == "django/django" else "pytest"
            test_cmd = (
                f'"{python}" "{_RUNNER_SCRIPT}" --base {base_sha} --runner {runner} '
                '--junitxml "{junit_path}" --required {required_tests}'
            )
            bus = EventBus(run_id=f"bench_{inst.instance_id}", events_path=run_dir / "events.jsonl")
            snapshots = PatchSnapshots(repo_dir, base_sha)
            bus.subscribe(snapshots)
            pipeline = ParallelDAGPipeline(
                workspace_root=repo_dir,
                router=self.router_factory(self.app, tracker),
                config=bench_pipeline_config(self.cfg, gate_test_command=test_cmd),
                run_dir=run_dir,
                venv_path=venv_dir if result.env_ok else None,
                event_bus=bus,
                approval_callback=_auto_approve_plan,
                amendment_callback=_auto_reject,
                dependency_callback=_auto_reject,
            )
            try:
                outcome = pipeline.run(
                    build_goal(inst, include_hints=self.cfg.include_hints),
                    run_id=f"bench_{inst.instance_id}",
                )
                # Agents translate BudgetExceededError into a pipeline escalation.
                result.status = (
                    "budget_exceeded"
                    if tracker.budget_stopped and outcome.status != "completed"
                    else outcome.status
                )
                if outcome.status != "completed" and outcome.message:
                    result.error = outcome.message[:2000]
            except Exception as exc:  # noqa: BLE001 - budget stop, provider error, pipeline bug
                result.status = (
                    "budget_exceeded" if isinstance(exc, BudgetExceededError) else "error"
                )
                result.error = f"{type(exc).__name__}: {exc}"[:2000]
                (run_dir / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
            patch, result.patch_files, result.test_files_written = extract_patch(repo_dir, base_sha)
            patch, result.patch_files, result.patch_source = choose_submission(
                status=result.status, final=(patch, result.patch_files), snapshots=snapshots
            )
            if result.patch_source == "green_over_final" and patch:
                # Keep the discarded red diff next to the submission for inspection.
                final_patch, _, _ = extract_patch(repo_dir, base_sha)
                (inst_dir / "final_unverified.patch").write_text(final_patch, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - one bad instance must not end the run
            if isinstance(exc, BudgetExceededError):
                result.status = "budget_exceeded"
            result.error = f"{type(exc).__name__}: {exc}"[:2000]
            (run_dir / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        result.network_blocked, result.network_commands = network_attempts(run_dir)
        summary = tracker.summary()
        result.cost_usd = float(summary.get("total_cost_usd", 0.0))
        result.llm_calls = int(summary.get("calls", 0))
        result.patch_lines = patch.count("\n")
        result.duration_sec = round(time.perf_counter() - t0, 1)
        (inst_dir / "model.patch").write_text(patch, encoding="utf-8")
        self._append(
            self.predictions_path,
            {
                "instance_id": inst.instance_id,
                "model_name_or_path": self.model_name,
                "model_patch": patch,
            },
        )
        self._append(self.metrics_path, result.model_dump())
        return result

    @staticmethod
    def _append(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- reporting -----------------------------------------------------------------------------


def _resolved_ids(results_path: Path | None) -> set[str] | None:
    """Read resolved ids from an official harness or sb-cli report json."""
    if results_path is None:
        return None
    data = json.loads(results_path.read_text(encoding="utf-8"))
    for key in ("resolved_ids", "resolved"):
        if isinstance(data.get(key), list):
            return set(data[key])
    raise ValueError(f"No 'resolved_ids' list found in {results_path}")


def _network_line(rows: list[InstanceResult]) -> str:
    blocked = sum(r.network_blocked for r in rows)
    if not blocked:
        return (
            "- Network: agent shells ran with network commands blocked and proxies dead; "
            "0 network attempts recorded"
        )
    where = sum(1 for r in rows if r.network_blocked)
    return (
        f"- Network: {blocked} blocked network attempt(s) in {where} instance(s); "
        "see `network_commands` in metrics.jsonl"
    )


def build_report(
    out_dir: Path, *, results_path: Path | None = None, dataset_size: int | None = None
) -> str:
    metrics_path = out_dir / "metrics.jsonl"
    rows = [
        InstanceResult.model_validate_json(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = list({r.instance_id: r for r in rows}.values())
    n = len(rows)
    resolved = _resolved_ids(results_path)
    total_cost = sum(r.cost_usd for r in rows)
    lines = [
        f"# SWE-bench run report: `{out_dir.name}`",
        "",
        f"- Instances run: **{n}**" + (f" of {dataset_size}" if dataset_size else ""),
    ]
    if resolved is not None:
        hit = sum(1 for r in rows if r.instance_id in resolved)
        lines.append(f"- **Resolved: {hit}/{n} = {hit / n:.1%}**" if n else "- Resolved: n/a")
        if dataset_size:
            lines.append(
                f"- Resolved over the full split: {hit}/{dataset_size} = "
                f"{hit / dataset_size:.1%} (unrun instances count as unresolved)"
            )
    else:
        lines.append(
            "- Resolved: not graded yet (submit predictions.jsonl with sb-cli or the "
            "official harness, then pass --results)"
        )
    with_patch = sum(1 for r in rows if r.patch_files)
    lines += [
        f"- Non-empty patches: {with_patch}/{n}",
        f"- Pipeline completed (own gate green): {sum(r.status == 'completed' for r in rows)}/{n}",
        (
            f"- Budget stops: {sum(r.status == 'budget_exceeded' for r in rows)}, "
            f"errors: {sum(r.status == 'error' for r in rows)}"
        ),
        f"- Local test env ready: {sum(r.env_ok for r in rows)}/{n}",
        (
            f"- Total cost: ${total_cost:.2f}; per instance: ${total_cost / max(n, 1):.3f}"
            + (
                f"; per resolved: ${total_cost / max(1, len(resolved & {r.instance_id for r in rows})):.3f}"
                if resolved
                else ""
            )
        ),
        f"- LLM calls per instance: {sum(r.llm_calls for r in rows) / max(n, 1):.1f}",
        f"- Median wall time: {sorted(r.duration_sec for r in rows)[n // 2] if n else 0:.0f}s",
        "- Patches recovered after rollback: "
        + str(sum(r.patch_source in ("green", "snapshot") for r in rows)),
        "- Gate-green version submitted instead of a later unverified one: "
        + str(sum(r.patch_source == "green_over_final" for r in rows)),
        _network_line(rows),
        "",
        "| instance | status | resolved | files | patch | cost | env |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "" if resolved is None else ("yes" if r.instance_id in resolved else "no")
        lines.append(
            f"| {r.instance_id} | {r.status} | {mark} | {len(r.patch_files)} | "
            f"{r.patch_source} | ${r.cost_usd:.3f} | {'ok' if r.env_ok else 'no'} |"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


# --- CLI -----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agentic_swe.eval.swebench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="generate predictions.jsonl")
    run_p.add_argument("--out", required=True, type=Path)
    run_p.add_argument(
        "--dataset",
        default="verified",
        help="verified | lite | full | HF dataset name | local .json/.jsonl",
    )
    run_p.add_argument("--ids", default="", help="comma-separated instance ids")
    run_p.add_argument("--limit", type=int)
    run_p.add_argument("--offset", type=int, default=0)
    run_p.add_argument("--model", help="force every role onto this models.yaml alias")
    run_p.add_argument("--label", default="agentic-swe")
    run_p.add_argument("--budget", type=float, default=1.0, help="USD cap per instance")
    run_p.add_argument("--max-fix-rounds", type=int, default=3)
    run_p.add_argument("--max-replans", type=int, default=1)
    run_p.add_argument("--critic", action="store_true", help="enable Critic review (costlier)")
    run_p.add_argument("--no-env", action="store_true", help="skip local venv provisioning")
    run_p.add_argument("--hints", action="store_true", help="show hints_text (non-standard)")
    rep_p = sub.add_parser("report", help="summarise metrics (and official results)")
    rep_p.add_argument("--out", required=True, type=Path)
    rep_p.add_argument("--results", type=Path, help="official/sb-cli report json")
    rep_p.add_argument("--dataset-size", type=int)
    args = parser.parse_args(argv)

    if args.cmd == "report":
        print(
            build_report(
                args.out.resolve(), results_path=args.results, dataset_size=args.dataset_size
            )
        )
        return 0

    cfg = BenchConfig(
        out_dir=args.out,
        dataset=args.dataset,
        model=args.model,
        label=args.label,
        budget_usd=args.budget,
        max_fix_rounds=args.max_fix_rounds,
        max_replans=args.max_replans,
        critic=args.critic,
        setup_env=not args.no_env,
        include_hints=args.hints,
    )
    instances = load_instances(
        args.dataset,
        cache_dir=args.out.resolve().parent / "_datasets",
        ids=[i.strip() for i in args.ids.split(",") if i.strip()] or None,
        limit=args.limit,
        offset=args.offset,
    )
    runner = SWEBenchRunner(cfg)
    runner.run(instances)
    print(build_report(runner.out_dir))
    sb = SB_CLI_DATASET.get(args.dataset)
    if sb:
        print(
            f"Grade with: sb-cli submit {sb} test --predictions_path "
            f'"{runner.predictions_path}" --run_id {runner.out_dir.name}'
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
