"""Regression tests for P0 (security/isolation) & P1 (edit tolerance/decomposition/telemetry)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import BaseLLMAdapter, LLMRequest, LLMResponse, LLMRouter
from agentic_swe.core.state import TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp, DashboardServer
from agentic_swe.eval.models import EvalSummaryReport, TaskEvalResult
from agentic_swe.eval.replay import EventReplayAnalyzer
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.orchestrator.parallel_pipeline import ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import SerialPipeline
from agentic_swe.orchestrator.planning_service import build_plan_allocation
from agentic_swe.orchestrator.run_context import build_role_executor
from agentic_swe.tools.docker_executor import DockerExecutor
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy, validate_shell_command_policy
from tests.cockpit_assets import cockpit_bundle


def test_p0_shared_runtime_and_sensitive_path_exclusions(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def greet() -> str:\n    return 'hi'\n", encoding="utf-8"
    )
    (tmp_path / ".agent_workspace" / "runs" / "r1").mkdir(parents=True)
    (tmp_path / ".agent_workspace" / "runs" / "r1" / "state.json").write_text(
        '{"secret_marker": "LEAK_ME_NOT"}', encoding="utf-8"
    )
    (tmp_path / ".agent_workspace" / "desktop_profile").mkdir(parents=True)
    (tmp_path / ".agent_workspace" / "desktop_profile" / "Cookies").write_text(
        "LEAK_ME_NOT_COOKIE", encoding="utf-8"
    )
    (tmp_path / "desktop_profile_temp").mkdir()
    (tmp_path / "desktop_profile_temp" / "Local State").write_text("LEAK_LOCAL", encoding="utf-8")
    (tmp_path / ".agent_logs").mkdir()
    (tmp_path / ".agent_logs" / "tool.log").write_text("LEAK_ME_NOT_LOG", encoding="utf-8")
    (tmp_path / "cache.sqlite").write_text("LEAK_DB", encoding="utf-8")
    (tmp_path / "id_ed25519").write_text("PRIVATE_KEY", encoding="utf-8")

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))

    # 1. read_file denies runtime dirs, browser profiles, sqlite, and SSH keys
    for denied in (
        ".agent_workspace/runs/r1/state.json",
        ".agent_workspace/desktop_profile/Cookies",
        "desktop_profile_temp/Local State",
        ".agent_logs/tool.log",
        "cache.sqlite",
        "id_ed25519",
    ):
        res = ex.read_file(denied)
        assert res.ok is False, f"Expected read denial for {denied}"

    # 2. list_dir & ripgrep_search omit runtime and profile directories completely
    ls_res = ex.list_dir(".", max_depth=4)
    assert ls_res.ok
    assert ".agent_workspace" not in ls_res.output
    assert ".agent_logs" not in ls_res.output
    assert "desktop_profile" not in ls_res.output
    assert "app.py" in ls_res.output

    rg_res = ex.ripgrep_search("LEAK_ME_NOT")
    assert rg_res.ok
    assert rg_res.metadata["matches"] == 0

    # 3. RepoMapBuilder and ContextPacker share the same exclusion boundary
    rmap = RepoMapBuilder(tmp_path).build_for_role("architect")
    assert "src/app.py" in rmap.included_files
    assert not any(".agent_workspace" in p or "desktop_profile" in p for p in rmap.included_files)

    packer = ContextPacker(tmp_path)
    node = TaskNode(
        id="n1",
        title="Inspect app",
        description="Check app",
        target_files=["src/app.py"],
        context_refs={
            "file_slices": [
                {"path": ".agent_workspace/runs/r1/state.json", "start_line": 1, "end_line": 10},
                {"path": "src/app.py", "start_line": 1, "end_line": 5},
            ]
        },
    )
    pkt = packer.pack_for_node(role="coder", node=node)
    rendered = pkt.render_prompt_block()
    assert "LEAK_ME_NOT" not in rendered
    assert "def greet" in rendered


def test_p0_shell_allowlist_mode_blocks_chaining_and_unlisted_commands(tmp_path: Path) -> None:
    strict_policy = ExecutorPolicy.for_role("coder", shell_allowlist_mode=True)

    # Permitted commands (including venv-qualified python paths)
    assert validate_shell_command_policy("pytest -q tests/test_a.py", strict_policy) is None
    assert validate_shell_command_policy("python -m pytest -q", strict_policy) is None
    # A backslash is an escape character in POSIX shells, so the venv path is per-platform.
    venv_python = r".\.venv\Scripts\python.exe" if os.name == "nt" else "./.venv/bin/python3.12"
    assert validate_shell_command_policy(f"{venv_python} -m ruff check src", strict_policy) is None
    assert validate_shell_command_policy("git status --short", strict_policy) is None

    # Blocked unlisted commands & shell chaining bypass attempts
    for bad_cmd in (
        "curl https://example.com",
        "powershell -Command Get-Process",
        "pytest -q && echo pwned",
        "pytest -q; whoami",
        "pytest -q | cat",
        "python -m pytest > out.txt",
        "python -m pytest $(whoami)",
    ):
        err = validate_shell_command_policy(bad_cmd, strict_policy)
        assert err is not None, f"Expected allowlist denial for: {bad_cmd}"

    # Verify both LocalExecutor and DockerExecutor enforce the same allowlist
    local_ex = LocalExecutor(tmp_path, policy=strict_policy)
    r_local = local_ex.run_shell("pytest -q && whoami")
    assert r_local.ok is False
    assert "metacharacters" in (r_local.error or "")

    docker_ex = DockerExecutor(tmp_path, policy=strict_policy)
    r_docker = docker_ex.run_shell("curl https://example.com")
    assert r_docker.ok is False
    assert "allowed_shell_prefixes" in (r_docker.error or "")


def test_p0_docker_backend_factory_and_pipeline_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = ExecutorPolicy.for_role("coder", target_files=["src/a.py"], shell_allowlist_mode=True)

    ex_local = build_role_executor(tmp_path, policy=policy, backend="local")
    assert type(ex_local) is LocalExecutor

    ex_docker = build_role_executor(
        tmp_path, policy=policy, backend="docker", docker_image="python:3.11-slim"
    )
    assert isinstance(ex_docker, DockerExecutor)
    assert ex_docker.sandbox_config.image == "python:3.11-slim"
    assert ex_docker.policy.shell_allowlist_mode is True

    monkeypatch.setattr("agentic_swe.orchestrator.run_context.is_docker_available", lambda: True)
    ex_auto_on = build_role_executor(tmp_path, policy=policy, backend="auto")
    assert isinstance(ex_auto_on, DockerExecutor)

    monkeypatch.setattr("agentic_swe.orchestrator.run_context.is_docker_available", lambda: False)
    ex_auto_off = build_role_executor(tmp_path, policy=policy, backend="auto")
    assert type(ex_auto_off) is LocalExecutor

    # Verify SerialPipeline & ParallelPipelineConfig expose and honor backend/allowlist config
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])

    class _NoopAdapter(BaseLLMAdapter):
        def complete(self, model, request: LLMRequest, *, timeout_sec: float) -> LLMResponse:
            return LLMResponse(content="{}")

    router = LLMRouter(
        registry=cfg.registry,
        adapters={
            "anthropic": _NoopAdapter(),
            "openai": _NoopAdapter(),
            "gemini": _NoopAdapter(),
            "openai_compatible": _NoopAdapter(),
        },
    )
    p_cfg = ParallelPipelineConfig(
        executor_backend="docker",
        docker_image="python:3.12-alpine",
        shell_allowlist_mode=True,
    )
    pipe = SerialPipeline(workspace_root=tmp_path, router=router, config=p_cfg)
    built = pipe._make_role_executor(
        policy=ExecutorPolicy.for_role("coder", shell_allowlist_mode=p_cfg.shell_allowlist_mode),
        tool_log_dir=tmp_path / "logs",
    )
    assert isinstance(built, DockerExecutor)
    assert built.sandbox_config.image == "python:3.12-alpine"
    assert built.policy.shell_allowlist_mode is True


def test_p0_dashboard_session_token_loopback_guard_workspace_allowlist_and_audit_log(
    tmp_path: Path,
) -> None:
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    cfg.paths.workspace_root = tmp_path / "ws_state"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)
    allowed_dir = tmp_path / "allowed_repo"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "outside_repo"
    outside_dir.mkdir()

    service = BillingService(
        cfg.registry,
        calibration_store=BillingCalibrationStore(tmp_path / "cal.json"),
        scan_roots=[tmp_path],
    )
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=service,
        allowed_workspace_roots=[allowed_dir],
    )

    # 1. Auth token injected into HTML & enforced on mutating POST/DELETE routes
    app = DashboardApp(service, runtime=runtime, auth_token="tok-local-123")
    html = cockpit_bundle(app)
    assert '<meta name="cockpit-token" content="tok-local-123">' in html
    assert "X-Cockpit-Token" in html

    # Missing token -> 401
    unauth = app.handle(
        "POST",
        "/api/settings/global",
        json.dumps({"custom_global_instructions": "hi"}).encode("utf-8"),
    )
    assert unauth.status == 401

    # Valid token -> 200 and writes control_audit.jsonl
    auth_ok = app.handle(
        "POST",
        "/api/settings/global",
        json.dumps({"custom_global_instructions": "keep it concise"}).encode("utf-8"),
        headers={"X-Cockpit-Token": "tok-local-123"},
    )
    assert auth_ok.status == 200
    audit_file = cfg.paths.workspace_root / "control_audit.jsonl"
    assert audit_file.is_file()
    assert "update_global_settings" in audit_file.read_text(encoding="utf-8")

    # 2. Workspace allowlist rejects outside workspace with 403 Forbidden
    forbidden = app.handle(
        "POST",
        "/api/runs/start",
        json.dumps({"goal": "test", "workspace_root": str(outside_dir)}).encode("utf-8"),
        headers={"Authorization": "Bearer tok-local-123"},
    )
    assert forbidden.status == 403
    assert "allowed_workspace_roots" in forbidden.json()["error"]

    # 3. Non-loopback host binding refused without allow_remote=True + explicit token
    with pytest.raises(ValueError, match="non-loopback"):
        DashboardServer(service, runtime=runtime, host="0.0.0.0", port=0)


def test_p1_search_and_replace_trailing_ws_indent_tolerance_and_ambiguity_guard(
    tmp_path: Path,
) -> None:
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "sample.py"
    target.write_bytes(
        b"class Calc:\r\n"
        b"    def compute(self, x: int) -> int:  \r\n"
        b"        total = x + 1\r\n"
        b"        return total\r\n"
        b"\r\n"
        b"    def dup_a(self) -> int:\r\n"
        b"        return 42\r\n"
        b"\r\n"
        b"    def dup_b(self) -> int:\r\n"
        b"        return 42\r\n"
    )
    ex = LocalExecutor(
        tmp_path, policy=ExecutorPolicy.for_role("coder", target_files=["src/sample.py"])
    )

    # 1. Trailing-whitespace mismatch succeeds cleanly & preserves CRLF
    r_ws = ex.search_and_replace(
        "src/sample.py",
        "    def compute(self, x: int) -> int:\n        total = x + 1",
        "    def compute(self, x: int) -> int:\n        total = x + 2",
    )
    assert r_ws.ok, r_ws.error
    assert r_ws.metadata["match_mode"] == "trailing_ws"
    raw_after_ws = target.read_bytes().decode("utf-8")
    assert "\r\n" in raw_after_ws
    assert "        total = x + 2\r\n" in raw_after_ws

    # 2. Indentation-shifted old_text succeeds & auto-reindents replacement to matched 8-space block!
    r_ind = ex.search_and_replace(
        "src/sample.py",
        "total = x + 2\nreturn total",
        "total = x * 10\nreturn total",
    )
    assert r_ind.ok, r_ind.error
    assert r_ind.metadata["match_mode"] == "indent_tolerant"
    raw_after_ind = target.read_bytes().decode("utf-8")
    assert "        total = x * 10\r\n        return total\r\n" in raw_after_ind

    # 3. Ambiguous indented block MUST be rejected instead of corrupting the wrong function
    r_amb = ex.search_and_replace("src/sample.py", "return 42", "return 99")
    assert r_amb.ok is False
    assert "matched 2 times" in (r_amb.error or "")


def test_p1_extracted_planning_allocation_and_eval_telemetry(tmp_path: Path) -> None:
    plan = ArchitectPlan(
        summary="拆分任务测试",
        nodes=[
            TaskNodeSpec(
                id="n1",
                title="实现核心模块",
                description="编写 src/core.py",
                target_files=["src/core.py"],
                test_files=["tests/test_core.py"],
            )
        ],
    )
    items, text = build_plan_allocation(plan)
    assert len(items) == 1
    assert "n1" in text and "src/core.py" in text

    # Seed events.jsonl with truncation, tool error, and redundant read_file calls
    ev_path = tmp_path / "events.jsonl"
    bus = EventBus(run_id="r_tel", events_path=ev_path)
    bus.emit(
        "AGENT_STEP",
        role="coder",
        node_id="n1",
        summary="step 1",
        data={"stop_reason": "length", "tools_called": ["read_file(src/core.py)"]},
    )
    bus.emit(
        "AGENT_STEP",
        role="coder",
        node_id="n1",
        summary="step 2",
        data={"stop_reason": "stop", "tools_called": ["read_file(src/core.py)"]},
    )
    bus.emit(
        "CODER_FINISHED",
        role="coder",
        node_id="n1",
        summary="done",
        data={
            "tool_calls": 3,
            "tool_traces": [
                {"step": 1, "tool": "read_file", "ok": True, "truncated": True},
                {"step": 2, "tool": "search_and_replace", "ok": False, "truncated": False},
            ],
        },
    )
    bus.emit("PIPELINE_COMPLETED", summary="done")

    metrics = EventReplayAnalyzer.replay_file(ev_path)
    assert metrics.truncation_count == 2  # 1 stop_reason=length + 1 tool_trace truncated
    assert metrics.tool_errors_reported == 1
    assert metrics.redundant_read_count == 1  # second read of src/core.py by coder on n1

    # Zero-division safety when passed_tasks == 0 vs positive pass_count
    zero_report = EvalSummaryReport(
        total_tasks=1,
        passed_tasks=0,
        total_cost_usd=0.42,
        cost_per_pass_usd=None,
        total_truncations=2,
        total_redundant_reads=1,
        results=[
            TaskEvalResult(
                task_id="t1",
                title="Fail",
                passed=False,
                pipeline_status="escalated",
                eval_gate_passed=False,
                truncation_count=2,
                redundant_read_count=1,
                cost_usd=0.42,
            )
        ],
    )
    md_zero = zero_report.to_markdown()
    assert "Cost / Passed Task | N/A" in md_zero
    assert "Truncations / Redundant Reads | 2 / 1" in md_zero

    ok_report = zero_report.model_copy(
        update={"passed_tasks": 2, "total_tasks": 2, "cost_per_pass_usd": 0.21}
    )
    assert "Cost / Passed Task | $0.2100" in ok_report.to_markdown()


def test_integration_gate_uses_target_workspace_venv_python(tmp_path: Path) -> None:
    """IntegrationGate must invoke the target repo's .venv python, never the host Cockpit venv."""
    import os

    from agentic_swe.orchestrator.gates import IntegrationGate

    repo = tmp_path / "ext_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    fake_venv = repo / ".venv"
    bin_dir = fake_venv / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    fake_py = bin_dir / ("python.exe" if os.name == "nt" else "python")
    fake_py.write_bytes(b"")

    # 1. Explicit venv_path selected
    gate_explicit = IntegrationGate(repo, venv_path=fake_venv)
    assert Path(gate_explicit._resolve_target_python()).resolve() == fake_py.resolve()

    # 2. Auto-detected .venv inside target workspace even when venv_path=None
    gate_auto = IntegrationGate(repo)
    assert Path(gate_auto._resolve_target_python()).resolve() == fake_py.resolve()


def test_scrubber_preserves_python_secret_key_code_while_redacting_real_secrets(
    tmp_path: Path,
) -> None:
    """read_file/git_diff/run_shell must NEVER turn `secret_key=\"secret-key\"` into `[REDACTED]`."""
    from agentic_swe.tools.scrubber import scrub_secrets

    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    code_sample = (
        'def make_signer(secret_key: str = "secret-key"):\n'
        "    return Signer(secret_key=secret_key, key=self.secret_key)\n"
        'real_leak = "sk-proj-1234567890abcdefghijklmnop"\n'
    )
    (tmp_path / "tests" / "test_timed.py").write_text(code_sample, encoding="utf-8")

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("tester"))
    rf = ex.read_file("tests/test_timed.py")
    assert rf.ok
    assert 'secret_key: str = "secret-key"' in rf.output
    assert "secret_key=secret_key" in rf.output
    assert "sk-proj-1234567890" not in rf.output
    assert "[REDACTED:OPENAI_KEY]" in rf.output

    # Even with generic KV scrubbing enabled (run_shell output), benign test keys & Python refs stay intact
    shell_out = (
        'secret_key="secret-key"\nsecret_key=self.secret_key\nMY_API_KEY=supersecretvalue999\n'
    )
    scrubbed = scrub_secrets(shell_out, scrub_generic_kv=True)
    assert 'secret_key="secret-key"' in scrubbed
    assert "secret_key=self.secret_key" in scrubbed
    assert "supersecretvalue999" not in scrubbed
    assert "MY_API_KEY=[REDACTED]" in scrubbed


def test_chinese_output_guard_detection_and_zero_cost_for_chinese() -> None:
    """needs_chinese_localization must flag English prose while skipping already-Chinese text and tracebacks."""
    from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
    from agentic_swe.core.chinese_guard import (
        ChineseOutputGuard,
        needs_chinese_localization,
    )

    assert needs_chinese_localization("Implement max_future_age guard and public exception") is True
    assert (
        needs_chinese_localization(
            "The locked test file failed due to a mismatch between expected and actual keys."
        )
        is True
    )
    assert (
        needs_chinese_localization(
            "为 `TimedSerializer` 新增 `max_future_age` 参数与 `BadFutureTimeSignature` 异常，修改 `src/itsdangerous/timed.py`"
        )
        is False
    )
    assert (
        needs_chinese_localization(
            "Traceback (most recent call last):\n"
            '  File "src/itsdangerous/timed.py", line 42, in loads\n'
            "AssertionError: expected BadFutureTimeSignature"
        )
        is False
    )

    class _FailIfCalledRouter:
        def complete_for_role(self, **_kwargs: object) -> object:
            raise AssertionError("Router should NOT be called when plan is already Chinese!")

    zh_plan = ArchitectPlan(
        summary="在 TimedSerializer 中新增未来时间戳校验参数 max_future_age。",
        nodes=[
            TaskNodeSpec(
                id="future_guard",
                title="实现 max_future_age 参数与异常导出",
                description="修改 src/itsdangerous/timed.py 并导出 BadFutureTimeSignature。",
                target_files=["src/itsdangerous/timed.py"],
                test_files=["tests/test_timed.py"],
                acceptance_criteria=["超出 max_future_age 时抛出 BadFutureTimeSignature"],
            )
        ],
    )
    guard = ChineseOutputGuard(_FailIfCalledRouter(), enabled=True)  # type: ignore[arg-type]
    out_plan, out_reasoning = guard.ensure_chinese_plan(
        zh_plan, reasoning_preview="已核查 timed.py 源码，确定新增异常类继承关系。"
    )
    assert out_plan.summary == zh_plan.summary
    assert out_reasoning == "已核查 timed.py 源码，确定新增异常类继承关系。"


def test_chinese_output_guard_localizes_plan_critic_and_markdown_preserving_symbols() -> None:
    """ChineseOutputGuard must batch-translate English decision outputs while preserving code paths/IDs."""
    from types import SimpleNamespace

    from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
    from agentic_swe.agents.critic import CriticFinding, CriticReview
    from agentic_swe.core.chinese_guard import ChineseOutputGuard
    from agentic_swe.core.llm_router import LLMRouterError

    calls: list[dict[str, object]] = []

    class _FakeTranslatorRouter:
        registry = SimpleNamespace(roles={"librarian": object(), "architect": object()})

        def complete_for_role(
            self, *, role: str, request: object, node_id: str | None = None
        ) -> object:
            calls.append({"role": role, "node_id": node_id})
            user_text = request.messages[-1].content  # type: ignore[attr-defined]
            if "Markdown" in user_text:
                return SimpleNamespace(
                    content="## 架构审查结论\n- `src/itsdangerous/timed.py` 缺少未来时间校验。"
                )
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "plan_summary": "在 TimedSerializer 中新增 max_future_age 防护与公开异常。",
                        "n0_title": "实现 max_future_age 校验与异常类",
                        "n0_desc": "更新 src/itsdangerous/timed.py 以拦截超前时间戳。",
                        "n0_ac0": "时间戳超前超过 max_future_age 时抛出 BadFutureTimeSignature",
                        "reasoning_preview": "已阅读 timed.py，确认签名时间戳解析入口在 loads 方法。",
                        "review_summary": "方案整体合理，但需确认异常继承自 BadTimeSignature。",
                        "f0_claim": "BadFutureTimeSignature 必须继承自 BadTimeSignature 以保持向后兼容。",
                        "f0_rec": "在 src/itsdangerous/exc.py 中将父类设为 BadTimeSignature。",
                        "f0_ev": "已核查 src/itsdangerous/exc.py 第 40 行异常层级。",
                    },
                    ensure_ascii=False,
                )
            )

    guard = ChineseOutputGuard(_FakeTranslatorRouter(), enabled=True)  # type: ignore[arg-type]

    en_plan = ArchitectPlan(
        summary="Add max_future_age guard and public exception to TimedSerializer.",
        nodes=[
            TaskNodeSpec(
                id="future_timestamp_guard",
                title="Implement max_future_age guard and public exception",
                description="Update src/itsdangerous/timed.py to reject future timestamps.",
                target_files=["src/itsdangerous/timed.py"],
                test_files=["tests/test_timed.py"],
                acceptance_criteria=[
                    "Raise BadFutureTimeSignature when timestamp exceeds max_future_age"
                ],
            )
        ],
    )
    zh_plan, zh_reason = guard.ensure_chinese_plan(
        en_plan,
        reasoning_preview="Inspected timed.py and verified that timestamp loading happens inside loads.",
    )
    assert len(calls) == 1
    assert calls[0]["role"] == "librarian"
    assert zh_plan.summary == "在 TimedSerializer 中新增 max_future_age 防护与公开异常。"
    assert zh_plan.nodes[0].id == "future_timestamp_guard"
    assert zh_plan.nodes[0].target_files == ["src/itsdangerous/timed.py"]
    assert zh_plan.nodes[0].title == "实现 max_future_age 校验与异常类"
    assert "BadFutureTimeSignature" in zh_plan.nodes[0].acceptance_criteria[0]
    assert "timed.py" in zh_reason and "已阅读" in zh_reason

    en_review = CriticReview(
        approved=False,
        summary="The plan looks mostly solid, but exception inheritance needs verification.",
        findings=[
            CriticFinding(
                severity="Blocker",
                node_id="future_timestamp_guard",
                location="src/itsdangerous/exc.py",
                claim="BadFutureTimeSignature must subclass BadTimeSignature for compatibility.",
                verified_evidence="Checked exception hierarchy in src/itsdangerous/exc.py line 40.",
                recommendation="Subclass BadTimeSignature inside src/itsdangerous/exc.py.",
            )
        ],
    )
    zh_review, _ = guard.ensure_chinese_critic_review(en_review)
    assert "向后兼容" in zh_review.findings[0].claim
    assert zh_review.findings[0].severity == "Blocker"

    zh_md = guard.ensure_chinese_markdown(
        "## Audit Report\n- `src/itsdangerous/timed.py` lacks future timestamp validation."
    )
    assert "架构审查结论" in zh_md

    # Fail-open check: router failure must never crash the caller
    class _BrokenRouter:
        def complete_for_role(self, **_kwargs: object) -> object:
            raise LLMRouterError("offline")

    broken_guard = ChineseOutputGuard(_BrokenRouter(), enabled=True)  # type: ignore[arg-type]
    fallback_plan, _ = broken_guard.ensure_chinese_plan(en_plan)
    assert fallback_plan.summary == en_plan.summary


def test_parallel_pipeline_enforces_chinese_before_workbench_emission(tmp_path: Path) -> None:
    """When enforce_chinese_output=True, English Architect/Critic outputs must be localized before EventBus/State."""
    from types import SimpleNamespace

    from agentic_swe.core.event_bus import EventBus
    from agentic_swe.core.llm_router import LLMResponse
    from agentic_swe.orchestrator.parallel_pipeline import (
        ParallelDAGPipeline,
        ParallelPipelineConfig,
    )

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    (repo / "tests" / "test_app.py").write_text(
        "from app import greet\ndef test_greet():\n    assert greet() == 'hi'\n",
        encoding="utf-8",
    )

    class _ScriptedRouter:
        cost_tracker = None
        registry = SimpleNamespace(
            roles={"architect": object(), "critic": object(), "librarian": object()}
        )

        def complete_for_role(
            self, *, role: str, request: object, node_id: str | None = None, **_kw: object
        ) -> LLMResponse:
            if role == "architect":
                return LLMResponse(
                    content=json.dumps(
                        {
                            "summary": "Add greeting helper with uppercase formatting option.",
                            "nodes": [
                                {
                                    "id": "greet_node",
                                    "title": "Add uppercase flag to greet helper",
                                    "description": "Update src/app.py to accept an uppercase boolean argument.",
                                    "depends_on": [],
                                    "target_files": ["src/app.py"],
                                    "test_files": ["tests/test_app.py"],
                                    "acceptance_criteria": [
                                        "greet(upper=True) returns uppercase HI string"
                                    ],
                                }
                            ],
                        }
                    ),
                    reasoning="Inspected src/app.py and determined a single node is sufficient.",
                    model_alias="mock-arch",
                    stop_reason="stop",
                )
            if role == "critic":
                return LLMResponse(
                    content=json.dumps(
                        {
                            "approved": True,
                            "summary": "Plan is clean and has no blocking architectural defects.",
                            "findings": [],
                        }
                    ),
                    reasoning="Verified src/app.py exists and target_files are strictly scoped.",
                    model_alias="mock-critic",
                    stop_reason="stop",
                )
            # role == "librarian" (ChineseOutputGuard batched translation)
            if node_id == "architect_plan":
                return LLMResponse(
                    content=json.dumps(
                        {
                            "plan_summary": "为 greet 辅助函数新增大写格式化开关。",
                            "n0_title": "为 greet 函数新增 upper 参数",
                            "n0_desc": "更新 src/app.py 以支持大写输出选项。",
                            "n0_ac0": "调用 greet(upper=True) 返回大写字符串 HI",
                            "reasoning_preview": "已核查 src/app.py，确认单节点即可完成需求。",
                        },
                        ensure_ascii=False,
                    ),
                    model_alias="mock-lib",
                    stop_reason="stop",
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "review_summary": "方案结构清晰，未发现阻塞性架构缺陷。",
                        "reasoning_preview": "已核实 src/app.py 存在且改动边界合规。",
                    },
                    ensure_ascii=False,
                ),
                model_alias="mock-lib",
                stop_reason="stop",
            )

    run_dir = tmp_path / "run_out"
    bus = EventBus(run_id="r_zh_guard", events_path=run_dir / "events.jsonl")
    pipe = ParallelDAGPipeline(
        workspace_root=repo,
        router=_ScriptedRouter(),  # type: ignore[arg-type]
        config=ParallelPipelineConfig(
            require_plan_approval=True,
            enable_critic_review=True,
            enforce_chinese_output=True,
            enable_repo_map=False,
        ),
        run_dir=run_dir,
        event_bus=bus,
    )
    res = pipe.run("为 greet 增加大写开关", run_id="r_zh_guard")
    assert res.status == "waiting_for_approval"

    # State persisted to workbench must be Simplified Chinese
    assert "新增大写格式化开关" in (res.state.plan_summary or "")
    assert res.state.nodes["greet_node"].title == "为 greet 函数新增 upper 参数"
    assert "方案结构清晰" in res.state.debate_history[0].summary

    # EventBus payloads streamed to Cockpit UI must ALSO be Simplified Chinese
    plan_ev = next(e for e in bus.events if e.event_type == "ARCHITECT_PLAN_CREATED")
    assert "新增大写格式化开关" in plan_ev.data["summary"]
    assert "为 greet 函数新增 upper 参数" in plan_ev.data["allocation_text"]
    assert "已核查 src/app.py" in plan_ev.data["reasoning_preview"]

    critic_ev = next(e for e in bus.events if e.event_type == "CRITIC_REVIEW_FINISHED")
    assert "方案结构清晰" in critic_ev.data["summary"]
    assert "已核实 src/app.py" in critic_ev.data["reasoning_preview"]
