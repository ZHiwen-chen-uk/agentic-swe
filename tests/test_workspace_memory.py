"""Tests for per-project persistent workspace memory, switching, and restart retention."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

import pytest

from agentic_swe.agents.architect import build_architect_task_prompt
from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.knowledge.context_packer import JsonlRAGStore, RAGEntry
from agentic_swe.knowledge.wiki_manager import WikiSectionUpdate
from agentic_swe.knowledge.workspace_memory import (
    WorkspaceMemoryStore,
    inspect_workspace_directory,
    workspace_storage_key,
)
from agentic_swe.orchestrator.pipeline import SerialPipeline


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

    know_b = app.handle("GET", f"/api/knowledge/snapshot?workspace={proj_b}").json()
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
    assert (
        restarted_status["workspace_memory"]["wiki_file_count"] == 2
    )  # architecture.md + workspace_history.md

    # 4. Resetting workbench clears screen pointers/chat WITHOUT deleting Wiki or run_records
    reset_res = restarted_runtime.reset_workspace_state()
    assert reset_res["status"]["active_run_id"] is None
    assert reset_res["status"]["chat_messages"] == []
    assert reset_res["status"]["workspace_memory"]["wiki_file_count"] == 2
    assert reset_res["status"]["workspace_memory"]["run_count"] == 1


def test_inspect_workspace_detects_parent_folder_even_with_accidental_git_dir(
    tmp_path: Path,
) -> None:
    bench = tmp_path / "agent_bench"
    # Simulate an accidental outer .git initialized by a previous misselected run
    (bench / ".git").mkdir(parents=True)
    child = _seed_project_dir(bench, "itsdangerous")
    (child / "pyproject.toml").write_text("[project]\nname = 'itsdangerous'\n", encoding="utf-8")
    (child / ".git").mkdir()

    insp_parent = inspect_workspace_directory(bench)
    assert insp_parent.kind == "parent_of_projects"
    assert insp_parent.needs_confirmation is True
    assert insp_parent.recommended_path is not None
    assert Path(insp_parent.recommended_path).resolve() == child.resolve()
    assert len(insp_parent.candidates) == 1
    assert insp_parent.candidates[0].name == "itsdangerous"

    insp_child = inspect_workspace_directory(child)
    assert insp_child.kind == "valid_project"
    assert insp_child.needs_confirmation is False

    # Depth-2 grouping folder detection (e.g. bench/python/flask_ext)
    grouped = tmp_path / "grouped_bench"
    nested_repo = _seed_project_dir(grouped / "python", "flask_ext")
    insp_grouped = inspect_workspace_directory(grouped)
    assert insp_grouped.kind == "parent_of_projects"
    assert insp_grouped.recommended_path == str(nested_repo.resolve())

    # Non-empty uninitialized non-project folder requires confirmation
    misc = tmp_path / "downloads"
    misc.mkdir()
    (misc / "notes.txt").write_text("random notes\n", encoding="utf-8")
    insp_misc = inspect_workspace_directory(misc)
    assert insp_misc.kind == "uninitialized_non_project"
    assert insp_misc.needs_confirmation is True

    # Completely empty folder is allowed for greenfield project scaffolding
    empty = tmp_path / "greenfield_empty"
    empty.mkdir()
    insp_empty = inspect_workspace_directory(empty)
    assert insp_empty.kind == "valid_project"
    assert insp_empty.needs_confirmation is False


def test_start_run_blocks_parent_directory_and_startup_auto_redirects_to_child(
    tmp_path: Path,
) -> None:
    bench = tmp_path / "agent_bench"
    child = _seed_project_dir(bench, "itsdangerous")
    (child / "pyproject.toml").write_text("[project]\nname = 'itsdangerous'\n", encoding="utf-8")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=child, models_yaml=models_yaml)
    cfg.paths.workspace_root = tmp_path / "cockpit_state"
    cfg.paths.global_wiki_dir = cfg.paths.workspace_root / "global_wiki"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)

    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime, auth_token="tok_guard")
    headers = {"X-Cockpit-Token": "tok_guard"}

    # 1. Inspect endpoint flags parent directory
    insp_resp = app.handle("GET", f"/api/workspace/inspect?path={quote(str(bench))}")
    assert insp_resp.status == 200
    insp_data = insp_resp.json()
    assert insp_data["kind"] == "parent_of_projects"
    assert insp_data["needs_confirmation"] is True
    assert Path(insp_data["recommended_path"]).resolve() == child.resolve()

    # 2. Starting a run on the parent folder is blocked with 409 BEFORE git init or run creation
    start_resp = app.handle(
        "POST",
        "/api/runs/start",
        json.dumps({"goal": "实现时间戳超前保护", "workspace_root": str(bench)}).encode("utf-8"),
        headers=headers,
    )
    assert start_resp.status == 409
    err_payload = start_resp.json()
    assert err_payload["code"] == "WORKSPACE_CONFIRMATION_REQUIRED"
    assert (
        Path(err_payload["workspace_inspection"]["recommended_path"]).resolve() == child.resolve()
    )
    assert runtime.cockpit_status()["running"] is False
    assert not (bench / ".git").exists()

    # 3. Direct SerialPipeline guard also refuses auto_init_git on a parent wrapper directory
    direct_pipeline = SerialPipeline(
        workspace_root=bench,
        router=LLMRouter(registry=cfg.registry),
        run_dir=tmp_path / "direct_run",
    )
    with pytest.raises(RuntimeError, match="itsdangerous"):
        direct_pipeline.run("实现时间戳超前保护")
    assert not (bench / ".git").exists()

    # 4. Legacy recent_workspaces.json with parent folder auto-redirects to child repo on startup,
    #    and select_workspace(remove_previous=...) cleans the parent entry from recents.
    recent_file = cfg.paths.workspace_root / "recent_workspaces.json"
    recent_file.write_text(
        json.dumps([str(bench.resolve()), str(child.resolve())]), encoding="utf-8"
    )
    restarted = CockpitRuntime(
        app_config=cfg,
        billing_service=BillingService.from_app_config(cfg),
    )
    assert Path(restarted.cockpit_status()["workspace_root"]).resolve() == child.resolve()

    sel_resp = app.handle(
        "POST",
        "/api/workspace/select",
        json.dumps({"workspace_root": str(child), "remove_previous": str(bench)}).encode("utf-8"),
        headers=headers,
    )
    assert sel_resp.status == 200
    saved_recents = json.loads(recent_file.read_text(encoding="utf-8"))
    assert str(bench.resolve()) not in saved_recents
    assert str(child.resolve()) in saved_recents

    # 5. Cockpit HTML includes the interactive workspace confirmation modal
    index_html = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "agentic_swe"
        / "dashboard"
        / "static"
        / "index.html"
    ).read_text(encoding="utf-8")
    assert 'id="workspaceConfirmModal"' in index_html
    assert "WORKSPACE_CONFIRMATION_REQUIRED" in index_html


def test_multi_session_per_project_lifecycle_and_legacy_migration(tmp_path: Path) -> None:
    proj_a = _seed_project_dir(tmp_path, "proj_multi_a")
    proj_b = _seed_project_dir(tmp_path, "proj_multi_b")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=proj_a, models_yaml=models_yaml)
    cfg.paths.workspace_root = tmp_path / "cockpit_multi_state"
    cfg.paths.global_wiki_dir = cfg.paths.workspace_root / "global_wiki"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)

    # 1. Seed a legacy flat session.json (no `sessions` list) for proj_a -> must auto-migrate
    store = WorkspaceMemoryStore(
        cfg.paths.workspace_root / "projects",
        global_wiki_dir=cfg.paths.global_wiki_dir,
    )
    handle_a = store.for_workspace(proj_a)
    handle_a.session_path.parent.mkdir(parents=True, exist_ok=True)
    handle_a.session_path.write_text(
        json.dumps(
            {
                "workspace_root": str(proj_a.resolve()),
                "workspace_key": handle_a.workspace_key,
                "last_run_id": "run_legacy_1",
                "chat_messages": [
                    {
                        "role_label": "你 (研发目标)",
                        "text": "优化数据库连接池超时逻辑",
                        "cls": "user",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime, auth_token="tok_sess")
    headers = {"X-Cockpit-Token": "tok_sess"}

    status0 = app.handle("GET", "/api/cockpit/status").json()
    assert status0["active_session_id"] is not None
    assert "优化数据库连接池" in status0["active_session_title"]
    assert len(status0["sessions"]) == 1
    first_sid = status0["active_session_id"]
    assert status0["chat_messages"][0]["text"] == "优化数据库连接池超时逻辑"

    # 2. Create a 2nd session under the SAME project -> fresh empty chat while preserving session 1
    r_create = app.handle(
        "POST",
        "/api/sessions/create",
        json.dumps({"workspace_root": str(proj_a)}).encode("utf-8"),
        headers=headers,
    )
    assert r_create.status == 200
    created_data = r_create.json()
    second_sid = created_data["session_id"]
    assert second_sid != first_sid
    assert len(created_data["sessions"]) == 2
    assert created_data["status"]["chat_messages"] == []
    assert created_data["status"]["active_run_id"] is None

    # Append distinct chat & run pointer to session 2 -> auto-derives title from user message
    runtime.workspace_memory.append_chat_bubble(
        proj_a,
        role_label="你 (研发目标)",
        text="重构前端权限路由守卫",
        cls="user",
        session_id=second_sid,
    )
    runtime.workspace_memory.record_run_outcome(
        proj_a,
        run_id="run_sess2",
        goal="重构前端权限路由守卫",
        status="completed",
        plan_summary="路由守卫已完成。",
        session_id=second_sid,
    )

    # 3. Switch back to session 1 inside proj_a -> restores session 1 chat & run_id cleanly
    r_sel1 = app.handle(
        "POST",
        "/api/sessions/select",
        json.dumps({"workspace_root": str(proj_a), "session_id": first_sid}).encode("utf-8"),
        headers=headers,
    )
    assert r_sel1.status == 200
    sel1_data = r_sel1.json()
    assert sel1_data["status"]["active_session_id"] == first_sid
    assert sel1_data["status"]["active_run_id"] == "run_legacy_1"
    assert sel1_data["status"]["chat_messages"][0]["text"] == "优化数据库连接池超时逻辑"

    # 4. Rename session 2
    r_ren = app.handle(
        "POST",
        "/api/sessions/rename",
        json.dumps(
            {"workspace_root": str(proj_a), "session_id": second_sid, "title": "路由守卫重构"}
        ).encode("utf-8"),
        headers=headers,
    )
    assert r_ren.status == 200
    assert r_ren.json()["title"] == "路由守卫重构"

    # 5. Create a session under proj_b and verify project_sessions lists BOTH projects' trees
    r_b = app.handle(
        "POST",
        "/api/sessions/create",
        json.dumps({"workspace_root": str(proj_b), "title": "Beta 性能压测"}).encode("utf-8"),
        headers=headers,
    )
    assert r_b.status == 200
    b_sid = r_b.json()["session_id"]
    st_both = app.handle("GET", "/api/cockpit/status").json()
    assert str(proj_a.resolve()) in st_both["project_sessions"]
    assert str(proj_b.resolve()) in st_both["project_sessions"]
    assert len(st_both["project_sessions"][str(proj_a.resolve())]) == 2
    assert any(s["session_id"] == b_sid for s in st_both["project_sessions"][str(proj_b.resolve())])

    # 6. Jump directly from proj_b into session 2 of proj_a via /api/sessions/select
    r_jump = app.handle(
        "POST",
        "/api/sessions/select",
        json.dumps({"workspace_root": str(proj_a), "session_id": second_sid}).encode("utf-8"),
        headers=headers,
    )
    assert r_jump.status == 200
    jump_st = r_jump.json()["status"]
    assert Path(jump_st["workspace_root"]).resolve() == proj_a.resolve()
    assert jump_st["active_session_id"] == second_sid
    assert jump_st["active_session_title"] == "路由守卫重构"
    assert jump_st["chat_messages"][0]["text"] == "重构前端权限路由守卫"

    # 7. Deleting active session switches cleanly to remaining session; deleting last auto-creates blank
    r_del2 = app.handle(
        "POST",
        "/api/sessions/delete",
        json.dumps({"workspace_root": str(proj_a), "session_id": second_sid}).encode("utf-8"),
        headers=headers,
    )
    assert r_del2.status == 200
    assert r_del2.json()["active_session_id"] == first_sid
    assert len(r_del2.json()["sessions"]) == 1

    r_del1 = app.handle(
        "POST",
        "/api/sessions/delete",
        json.dumps({"workspace_root": str(proj_a), "session_id": first_sid}).encode("utf-8"),
        headers=headers,
    )
    assert r_del1.status == 200
    assert r_del1.json()["active_session_id"] != first_sid
    assert len(r_del1.json()["sessions"]) == 1
    assert r_del1.json()["status"]["chat_messages"] == []

    # 8. Cockpit HTML contains multi-session controls & bottom-left HUD dock
    html = app.handle("GET", "/").text
    for expected_id in (
        "headerNewSessionBtn",
        "activeSessionPill",
        "billingWheelCard",
        "agentHudEdgeDock",
        "hudHoverPopover",
    ):
        assert expected_id in html
