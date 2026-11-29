"""Tests for per-project persistent workspace memory, switching, and restart retention."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agentic_swe.agents.architect import build_architect_task_prompt
from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.knowledge.context_packer import JsonlRAGStore, RAGEntry
from agentic_swe.knowledge.wiki_manager import WikiSectionUpdate
from agentic_swe.knowledge.workspace_memory import (
    WorkspaceMemoryStore,
    workspace_storage_key,
)


def _seed_project_dir(base: Path, name: str) -> Path:
    proj = base / name
    (proj / "src").mkdir(parents=True)
    (proj / "tests").mkdir()
    (proj / "src" / "mod.py").write_text(f"PROJECT = {name!r}\n", encoding="utf-8")
    return proj


def test_workspace_storage_key_and_per_project_isolation(tmp_path: Path) -> None:
    proj_a = _seed_project_dir(tmp_path, "project_alpha")
    proj_b = _seed_project_dir(tmp_path, "project_beta")

    assert workspace_storage_key(proj_a) != workspace_storage_key(proj_b)
    if os.name == "nt":
        assert workspace_storage_key(str(proj_a).upper()) == workspace_storage_key(
            str(proj_a).lower()
        )

    store = WorkspaceMemoryStore(
        tmp_path / "state" / "projects",
        global_wiki_dir=tmp_path / "state" / "global_wiki",
    )
    handle_a = store.for_workspace(proj_a)
    handle_b = store.for_workspace(proj_b)
    assert handle_a.project_wiki_dir != handle_b.project_wiki_dir
    assert handle_a.rag_jsonl_path != handle_b.rag_jsonl_path

    # Seed RAG pitfall (including Chinese keywords) + completed run on Project A ONLY
    handle_a.rag_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    entry = RAGEntry(
        id="pit_future_ts",
        title="时间签名超前校验优先级",
        content="联合传入 max_age 与 max_future_age 时必须单次采样当前时间。",
        tags=["timed", "signature"],
    )
    handle_a.rag_jsonl_path.write_text(
        json.dumps(entry.model_dump(), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rag_a = JsonlRAGStore(handle_a.rag_jsonl_path)
    assert len(rag_a.search("时间签名超前")) == 1

    store.record_run_outcome(
        proj_a,
        run_id="run_alpha_1",
        goal="为时间签名增加未来时间窗口校验",
        status="completed",
        plan_summary="已新增 SignatureTooNew 异常并补齐边界测试。",
        completed_nodes=["future_guard"],
        modified_files=["src/itsdangerous/timed.py"],
        commit_sha="462af6e367b20cc3caa7063222826de24c02c1e6",
        cost_usd=0.25,
    )

    # Project A gets auto-distilled workspace_history.md + memory brief; Project B stays clean
    assert (handle_a.project_wiki_dir / "workspace_history.md").is_file()
    assert not (handle_b.project_wiki_dir / "workspace_history.md").exists()

    brief_a = store.build_memory_brief(proj_a)
    assert "为时间签名增加未来时间窗口校验" in brief_a
    assert "时间签名超前校验优先级" in brief_a
    assert store.build_memory_brief(proj_b) == ""

    prompt = build_architect_task_prompt(goal="继续迭代序列化器", project_memory=brief_a)
    assert "## Retained Workspace Memory (This Project Only)" in prompt
    assert "SignatureTooNew" in prompt


def test_cockpit_multi_project_switching_restart_and_reset_preserves_memory(
    tmp_path: Path,
) -> None:
    proj_a = _seed_project_dir(tmp_path, "repo_alpha")
    proj_b = _seed_project_dir(tmp_path, "repo_beta")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=proj_a, models_yaml=models_yaml)
    cfg.paths.workspace_root = tmp_path / "cockpit_state"
    cfg.paths.global_wiki_dir = cfg.paths.workspace_root / "global_wiki"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)

    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime, auth_token="tok_mem")
    headers = {"X-Cockpit-Token": "tok_mem"}

    # Seed durable run artifacts & Wiki for Project A
    run_a_dir = cfg.paths.workspace_root / "runs" / "run_a01"
    run_a_dir.mkdir(parents=True)
    st_a = ProjectState(
        run_id="run_a01",
        goal="在 Alpha 项目实现缓存组件",
        workspace_root=str(proj_a),
        status="completed",
        plan_summary="Alpha 缓存模块已完成。",
        last_good_commit_sha="aaaa1111bbbb2222",
        nodes={
            "n_cache": TaskNode(
                id="n_cache",
                title="实现 Alpha 缓存",
                description="编写缓存核心逻辑",
                status="completed",
            )
        },
        execution_order=["n_cache"],
    )
    st_a.save(run_a_dir / "state.json")
    bus_a = EventBus(run_id="run_a01", events_path=run_a_dir / "events.jsonl")
    bus_a.emit("PIPELINE_COMPLETED", summary="Alpha 任务全部完成。")

    runtime.wiki_manager_for(proj_a).apply_updates(
        [
            WikiSectionUpdate(
                file_name="architecture.md",
                heading="Alpha 缓存架构",
                content="采用 LRU 淘汰策略。",
                mode="upsert",
            )
        ],
        commit_sha="aaaa1111bbbb2222",
    )
    runtime.workspace_memory.append_chat_bubble(
        proj_a, role_label="你 (研发目标)", text="在 Alpha 项目实现缓存组件", cls="user"
    )
    runtime.workspace_memory.record_run_outcome(
        proj_a,
        run_id="run_a01",
        goal="在 Alpha 项目实现缓存组件",
        status="completed",
        plan_summary="Alpha 缓存模块已完成。",
        completed_nodes=["n_cache"],
        modified_files=["src/mod.py"],
        commit_sha="aaaa1111bbbb2222",
        state_path=run_a_dir / "state.json",
        events_path=run_a_dir / "events.jsonl",
        agent_traces={"architect": {"output_summary": "Alpha 规划摘要"}},
    )

    # Seed distinct session & Wiki for Project B
    run_b_dir = cfg.paths.workspace_root / "runs" / "run_b02"
    run_b_dir.mkdir(parents=True)
    st_b = ProjectState(
        run_id="run_b02",
        goal="在 Beta 项目实现路由鉴权",
        workspace_root=str(proj_b),
        status="completed",
        plan_summary="Beta 路由鉴权已完成。",
        last_good_commit_sha="cccc3333dddd4444",
    )
    st_b.save(run_b_dir / "state.json")
    bus_b = EventBus(run_id="run_b02", events_path=run_b_dir / "events.jsonl")
    bus_b.emit("PIPELINE_COMPLETED", summary="Beta 鉴权完成。")

    runtime.wiki_manager_for(proj_b).apply_updates(
        [
            WikiSectionUpdate(
                file_name="architecture.md",
                heading="Beta 鉴权设计",
                content="采用 HMAC Token 校验。",
                mode="upsert",
            )
        ],
        commit_sha="cccc3333dddd4444",
    )
    runtime.workspace_memory.append_chat_bubble(
        proj_b, role_label="你 (研发目标)", text="在 Beta 项目实现路由鉴权", cls="user"
    )
    runtime.workspace_memory.record_run_outcome(
        proj_b,
        run_id="run_b02",
        goal="在 Beta 项目实现路由鉴权",
        status="completed",
        plan_summary="Beta 路由鉴权已完成。",
        commit_sha="cccc3333dddd4444",
        state_path=run_b_dir / "state.json",
        events_path=run_b_dir / "events.jsonl",
        agent_traces={"architect": {"output_summary": "Beta 规划摘要"}},
    )

    # 1. Switch to Project B -> sees ONLY Project B's state, chat, traces, and Wiki
    resp_b = app.handle(
        "POST",
        "/api/workspace/select",
        json.dumps({"workspace_root": str(proj_b)}).encode("utf-8"),
        headers=headers,
    )
    assert resp_b.status == 200
    data_b = resp_b.json()
    assert data_b["status"]["active_run_id"] == "run_b02"
    assert data_b["status"]["state"]["plan_summary"] == "Beta 路由鉴权已完成。"
    assert data_b["status"]["chat_messages"][0]["text"] == "在 Beta 项目实现路由鉴权"
    assert data_b["status"]["agent_traces"]["architect"]["output_summary"] == "Beta 规划摘要"

    know_b = app.handle(
        "GET", f"/api/knowledge/snapshot?workspace={proj_b}"
    ).json()
    b_headings = [h for f in know_b["wiki"]["files"] for h in f["headings"]]
    assert "Beta 鉴权设计" in b_headings
    assert "Alpha 缓存架构" not in b_headings

    # 2. Switch back to Project A -> Project A's full session & Wiki are intact!
    resp_a = app.handle(
        "POST",
        "/api/workspace/select",
        json.dumps({"workspace_root": str(proj_a)}).encode("utf-8"),
        headers=headers,
    )
    assert resp_a.status == 200
    data_a = resp_a.json()
    assert data_a["status"]["active_run_id"] == "run_a01"
    assert data_a["status"]["state"]["plan_summary"] == "Alpha 缓存模块已完成。"
    assert data_a["status"]["chat_messages"][0]["text"] == "在 Alpha 项目实现缓存组件"
    assert data_a["status"]["agent_traces"]["architect"]["output_summary"] == "Alpha 规划摘要"
    assert any("Alpha 任务全部完成" in e["summary"] for e in data_a["events"])

    # 3. Simulate full Cockpit restart -> restores Project A (most recent workspace) & its session
    restarted_runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=BillingService.from_app_config(cfg),
    )
    restarted_status = restarted_runtime.cockpit_status()
    assert Path(restarted_status["workspace_root"]).resolve() == proj_a.resolve()
    assert restarted_status["active_run_id"] == "run_a01"
    assert restarted_status["state"]["plan_summary"] == "Alpha 缓存模块已完成。"
    assert len(restarted_status["chat_messages"]) == 1
    assert restarted_status["workspace_memory"]["wiki_file_count"] == 2  # architecture.md + workspace_history.md

    # 4. Resetting workbench clears screen pointers/chat WITHOUT deleting Wiki or run_records
    reset_res = restarted_runtime.reset_workspace_state()
    assert reset_res["status"]["active_run_id"] is None
    assert reset_res["status"]["chat_messages"] == []
    assert reset_res["status"]["workspace_memory"]["wiki_file_count"] == 2
    assert reset_res["status"]["workspace_memory"]["run_count"] == 1
