"""Tests for SteeringController, Phase 3 CockpitRuntime APIs, and Windows desktop launcher."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from agentic_swe.config import AppConfig, ModelConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.llm_router import BaseLLMAdapter, LLMRequest, LLMResponse, LLMRouter, ToolCall
from agentic_swe.core.steering import SteeringController
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp, DashboardServer
from agentic_swe.desktop import find_windows_app_browser, launch_desktop_window
from agentic_swe.knowledge.wiki_manager import WikiManager
from tests.cockpit_assets import cockpit_bundle


def test_steering_controller_pause_resume_hint_and_abort() -> None:
    ctrl = SteeringController(block_on_pause=True)
    ctrl.inject_hint("Use strict types")
    sig1 = ctrl.poll(1)
    assert sig1.action == "inject_hint"
    assert sig1.hint == "Use strict types"

    # Pause blocks polling thread until resumed
    ctrl.pause()
    unblocked = threading.Event()

    def _worker() -> None:
        sig = ctrl.poll(2)
        if sig.action == "continue":
            unblocked.set()

    t = threading.Thread(target=_worker)
    t.start()
    time.sleep(0.15)
    assert not unblocked.is_set()
    ctrl.resume()
    t.join(timeout=2.0)
    assert unblocked.is_set()

    # Abort triggers immediate abort signal
    ctrl.abort("Stop now")
    sig_abort = ctrl.poll(3)
    assert sig_abort.action == "abort"
    assert sig_abort.hint == "Stop now"


class _CockpitMockAdapter(BaseLLMAdapter):
    def __init__(self) -> None:
        self._step: dict[str, int] = {}

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        sys_msg = request.messages[0].content if request.messages else ""
        if "Architect Agent" in sys_msg:
            role = "architect"
        elif "Coder Agent" in sys_msg:
            role = "coder"
        elif "Tester Agent" in sys_msg:
            role = "tester"
        elif "Critic Agent" in sys_msg:
            role = "critic"
        else:
            role = model.alias
        self._step[role] = self._step.get(role, 0) + 1
        step = self._step[role]
        if role == "architect":  # architect
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Single node demo",
                        "nodes": [
                            {
                                "id": "n_hi",
                                "title": "Say hi",
                                "description": "Create src/hi.py",
                                "target_files": ["src/hi.py"],
                                "test_files": ["tests/test_hi.py"],
                            }
                        ],
                    }
                )
            )
        if role == "coder":  # coder
            if step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="create_file",
                            arguments={
                                "path": "src/hi.py",
                                "content": "def hi() -> str:\n    return 'hi'\n",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": "Done"}))
        if role == "tester":  # tester
            if step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="create_file",
                            arguments={
                                "path": "tests/test_hi.py",
                                "content": "from hi import hi\n\ndef test_hi():\n    assert hi() == 'hi'\n",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"passed": True, "summary": "hi passed"}))
        return LLMResponse(content=json.dumps({"approved": True, "summary": "ok", "findings": []}))


def test_cockpit_runtime_live_run_approval_steering_and_knowledge_api(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)
    # Redirect runtime paths into tmp_path so tests never pollute real workspace
    cfg.paths.workspace_root = tmp_path / "ws_runtime"
    cfg.paths.log_dir = tmp_path / "ws_runtime" / "logs"
    cfg.paths.rag_dir = tmp_path / "ws_runtime" / "rag"
    cfg.paths.global_wiki_dir = tmp_path / "ws_runtime" / "global_wiki"
    cfg.paths.ensure_dirs()

    target_repo = tmp_path / "demo_repo"
    target_repo.mkdir()
    (target_repo / "src").mkdir()
    (target_repo / "tests").mkdir()

    wm = WikiManager(
        project_wiki_dir=cfg.paths.workspace_root / "project_wiki",
        global_wiki_dir=cfg.paths.global_wiki_dir,
    )
    prop = wm.propose_preference(
        category="style", rule="Prefer concise docstrings", evidence="test", source_run_id="r0"
    )

    store = BillingCalibrationStore(cfg.paths.workspace_root / "billing_baselines.json")
    billing = BillingService(
        cfg.registry, calibration_store=store, scan_roots=[cfg.paths.workspace_root]
    )

    adapter = _CockpitMockAdapter()

    def _router_factory(app_cfg: AppConfig, tracker: CostTracker) -> LLMRouter:
        return LLMRouter(
            registry=app_cfg.registry,
            cost_tracker=tracker,
            adapters={"gemini": adapter, "anthropic": adapter, "openai": adapter},
        )

    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=billing,
        wiki_manager=wm,
        router_factory=_router_factory,
    )
    for sid in ("cli_antigravity", "cli_codex", "cli_claude"):
        runtime.configure_cli_worker(seat_id=sid, enabled=False)
    app = DashboardApp(billing, runtime=runtime)

    # 1. Start live pipeline with require_approval=True (disabling critic for focused approval test)
    r_start = app.handle(
        "POST",
        "/api/runs/start",
        json.dumps(
            {
                "goal": "Create hi()",
                "workspace_root": str(target_repo),
                "enable_parallel": False,
                "enable_critic": False,
                "require_approval": True,
                "enable_librarian": False,
            }
        ).encode("utf-8"),
    )
    assert r_start.status == 200
    assert r_start.json()["ok"] is True

    # 2. Wait until Cockpit pauses at live plan approval gate
    deadline = time.time() + 10.0
    waiting = False
    while time.time() < deadline:
        st = app.handle("GET", "/api/cockpit/status").json()
        if st["steering"]["waiting_plan_approval"]:
            waiting = True
            break
        time.sleep(0.05)
    assert waiting is True

    # 3. Inject live hint & approve plan via Cockpit API
    r_hint = app.handle(
        "POST",
        "/api/steering",
        json.dumps({"action": "inject_hint", "hint": "Keep it clean"}).encode("utf-8"),
    )
    assert r_hint.status == 200

    r_app = app.handle(
        "POST",
        "/api/approvals/plan",
        json.dumps({"decision": "approved", "note": "Ship it"}).encode("utf-8"),
    )
    assert r_app.status == 200

    # 4. Wait until run finishes cleanly
    deadline = time.time() + 20.0
    final_status = None
    while time.time() < deadline:
        st = app.handle("GET", "/api/cockpit/status").json()
        if not st["running"] and st["state"] is not None:
            final_status = st["state"]["status"]
            break
        time.sleep(0.1)
    assert final_status == "completed"
    assert (target_repo / "src" / "hi.py").is_file()

    # 5. Knowledge snapshot & human preference proposal approval API
    r_know = app.handle("GET", f"/api/knowledge/snapshot?workspace={target_repo}")
    assert r_know.status == 200
    know = r_know.json()
    assert "src/hi.py" in know["repo_map"]["included_files"]
    assert len(know["wiki"]["pending_proposals"]) == 1

    r_pref = app.handle(
        "POST",
        "/api/knowledge/preferences/resolve",
        json.dumps({"proposal_id": prop.proposal_id, "approved": True}).encode("utf-8"),
    )
    assert r_pref.status == 200
    assert "Prefer concise docstrings" in wm.read_user_preferences()


def test_desktop_window_launcher_edge_app_mode(tmp_path: Path, monkeypatch) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)
    store = BillingCalibrationStore(tmp_path / "billing_baselines.json")
    billing = BillingService(cfg.registry, calibration_store=store, scan_roots=[tmp_path])
    srv = DashboardServer(billing, host="127.0.0.1", port=0)

    fake_edge = tmp_path / "msedge.exe"
    fake_edge.write_bytes(b"")
    launched_cmds: list[list[str]] = []

    class _DummyProc:
        def wait(self) -> int:
            return 0

    monkeypatch.setattr("agentic_swe.desktop.find_windows_app_browser", lambda: fake_edge)
    monkeypatch.setattr(
        "agentic_swe.desktop.subprocess.Popen",
        lambda cmd: (launched_cmds.append(cmd), _DummyProc())[1],
    )

    mode = launch_desktop_window(
        srv,
        width=1280,
        height=800,
        profile_dir=tmp_path / "profile",
        prefer_pywebview=False,
    )
    assert mode == "app_window:msedge.exe"
    assert len(launched_cmds) == 1
    assert any(arg.startswith("--app=http://127.0.0.1:") for arg in launched_cmds[0])
    assert "--window-size=1280,800" in launched_cmds[0]
    assert "--disable-background-mode" in launched_cmds[0]

    # Smoke-check real Windows Edge/Chrome discovery helper does not crash
    _ = find_windows_app_browser()


def test_desktop_launcher_handles_locked_profile_and_fast_exit_keepalive(
    tmp_path: Path, monkeypatch
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)
    store = BillingCalibrationStore(tmp_path / "billing_baselines.json")
    billing = BillingService(cfg.registry, calibration_store=store, scan_roots=[tmp_path])
    srv = DashboardServer(billing, host="127.0.0.1", port=0)

    fake_edge = tmp_path / "msedge.exe"
    fake_edge.write_bytes(b"")
    base_prof = tmp_path / "desktop_profile"
    base_prof.mkdir()
    launched_cmds: list[list[str]] = []

    class _DelegatedProc:
        pid = 99999

        def wait(self) -> int:
            return 0  # Simulates Edge handing off to existing process & exiting immediately

    monkeypatch.setattr("agentic_swe.desktop.find_windows_app_browser", lambda: fake_edge)
    monkeypatch.setattr(
        "agentic_swe.desktop._is_profile_dir_locked",
        lambda p: p == base_prof,
    )
    monkeypatch.setattr(
        "agentic_swe.desktop.subprocess.Popen",
        lambda cmd: (launched_cmds.append(cmd), _DelegatedProc())[1],
    )

    t0 = time.monotonic()
    mode = launch_desktop_window(
        srv,
        profile_dir=base_prof,
        prefer_pywebview=False,
        fast_exit_grace_sec=0.3,
        idle_shutdown_sec=0.1,
    )
    elapsed = time.monotonic() - t0
    assert mode == "app_window:msedge.exe"
    assert elapsed >= 0.25  # Fast-exit guard kept server alive instead of killing immediately!
    user_data_args = [a for a in launched_cmds[0] if a.startswith("--user-data-dir=")]
    assert len(user_data_args) == 1
    assert user_data_args[0] != f"--user-data-dir={base_prof}"
    assert "desktop_profile_s" in user_data_args[0]


def test_cockpit_roster_extensible_ai_slot_folder_picker_and_ui_elements(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)
    cfg.paths.workspace_root = tmp_path / "ws_ui"
    cfg.paths.log_dir = tmp_path / "ws_ui" / "logs"
    cfg.paths.rag_dir = tmp_path / "ws_ui" / "rag"
    cfg.paths.global_wiki_dir = tmp_path / "ws_ui" / "global_wiki"
    cfg.paths.ensure_dirs()

    picked_dir = tmp_path / "picked_project"
    picked_dir.mkdir()
    (picked_dir / "sub_a").mkdir()

    store = BillingCalibrationStore(cfg.paths.workspace_root / "billing_baselines.json")
    billing = BillingService(
        cfg.registry, calibration_store=store, scan_roots=[cfg.paths.workspace_root]
    )
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=billing,
        folder_picker_fn=lambda _init: str(picked_dir),
    )
    app = DashboardApp(billing, runtime=runtime)

    # 1. Verify redesigned HTML includes Billing Wheel, Codex Composer, Auto-Expanding Pixel Studio & Cubicles (without redundant role button)
    html = cockpit_bundle(app)
    assert "billingWheelSvg" in html
    assert "composerInput" in html
    assert "headerPickFolderBtn" in html
    assert "pixelOfficeCanvas" in html
    assert "drawBrandLogoSprite" in html
    assert "computeDynamicStudioLayout" in html
    assert "openAssignRolesBtn" not in html
    assert "assignRolesModal" not in html
    assert "confirmAddSeatBtn" in html
    assert "auxCubiclesTray" in html
    assert "tierExecutive" in html
    assert "tierEngineering" in html
    assert "预留 AI 工位" in html

    # 2. Roster returns Executive Council (Gemini Planner + GPT Red-Team Critic) + Lightweight Engineering
    r_ros = app.handle("GET", "/api/cockpit/roster")
    assert r_ros.status == 200
    ros_data = r_ros.json()
    stations = ros_data["stations"]
    exec_stations = [s for s in stations if s["tier"] == "executive"]
    assert {s["role"] for s in exec_stations} == {"critic", "architect"}
    assert {s["brand"] for s in exec_stations} >= {"gemini", "gpt"}
    assert any(s["brand"] == "gemini" for s in stations)
    assert any(s["brand"] == "gpt" for s in stations)
    assert any(s["role"] == "librarian" and s["visibility"] == "cubicle" for s in stations)
    assert len(ros_data["roles"]) >= 5
    assert len(ros_data["model_presets"]) >= 6

    # 3. Dynamically register a brand-new extensible AI (DeepSeek) into an on-demand cubicle
    r_reg = app.handle(
        "POST",
        "/api/cockpit/roster/register",
        json.dumps(
            {
                "alias": "deepseek-r1",
                "provider": "openai_compatible",
                "model_id": "deepseek-reasoner",
                "base_url": "https://api.deepseek.com/v1",
                "api_key_env": "DEEPSEEK_API_KEY",
                "station_title": "DeepSeek 推理席",
            }
        ).encode("utf-8"),
    )
    assert r_reg.status == 200
    reg_stations = r_reg.json()["roster"]["stations"]
    assert any(s["model_alias"] == "deepseek-r1" and s["brand"] == "deepseek" for s in reg_stations)

    # 4. Reassign tester role workstation to gpt-4o dynamically
    r_asg = app.handle(
        "POST",
        "/api/cockpit/roster/assign",
        json.dumps({"role": "tester", "model_alias": "gpt-4o"}).encode("utf-8"),
    )
    assert r_asg.status == 200
    tester_st = next(s for s in r_asg.json()["roster"]["stations"] if s["role"] == "tester")
    assert tester_st["model_alias"] == "gpt-4o"
    assert tester_st["brand"] == "gpt"

    # 4b. Batch role assignment + YAML persistence into an isolated temp models.yaml
    temp_yaml = tmp_path / "models_test.yaml"
    cfg.models_yaml_path = temp_yaml
    r_batch = app.handle(
        "POST",
        "/api/cockpit/roster/assign_batch",
        json.dumps(
            {
                "assignments": {
                    "architect": {"primary": "gemini-3-flash", "fallbacks": ["gemini-3.1-pro"]},
                    "critic": {"primary": "gpt-5.5", "fallbacks": ["gpt-5.4"]},
                    "coder": {"primary": "deepseek-r1", "fallbacks": ["gpt-5.4-mini"]},
                },
                "persist": True,
            }
        ).encode("utf-8"),
    )
    assert r_batch.status == 200
    assert temp_yaml.is_file()
    reloaded = AppConfig.load(project_root=project_root, models_yaml=temp_yaml)
    assert reloaded.registry.roles["architect"].primary == "gemini-3-flash"
    assert reloaded.registry.roles["critic"].primary == "gpt-5.5"
    assert reloaded.registry.roles["coder"].primary == "deepseek-r1"

    # 4c. Plural seats: add Coder #2 (gpt-4o) & Coder #3 (gpt-5.4-mini), swap #2 independently, then remove #3
    r_add2 = app.handle(
        "POST",
        "/api/cockpit/roster/seat/add",
        json.dumps({"role": "coder", "model_alias": "gpt-4o"}).encode("utf-8"),
    )
    assert r_add2.status == 200
    r_add3 = app.handle(
        "POST",
        "/api/cockpit/roster/seat/add",
        json.dumps({"role": "coder", "model_alias": "gpt-5.4-mini"}).encode("utf-8"),
    )
    assert r_add3.status == 200
    pools = r_add3.json()["roster"]["worker_pools"]
    assert len(pools["coder"]) == 3
    assert [w["model_alias"] for w in pools["coder"]] == ["deepseek-r1", "gpt-4o", "gpt-5.4-mini"]

    # Reassign only Coder #2 without changing Coder #1
    r_swap2 = app.handle(
        "POST",
        "/api/cockpit/roster/assign",
        json.dumps(
            {"role": "coder", "station_id": "station_coder_2", "model_alias": "gemini-3.1-pro"}
        ).encode("utf-8"),
    )
    assert r_swap2.status == 200
    pools2 = r_swap2.json()["roster"]["worker_pools"]
    assert [w["model_alias"] for w in pools2["coder"]] == [
        "deepseek-r1",
        "gemini-3.1-pro",
        "gpt-5.4-mini",
    ]

    # Remove Coder #3 cleanly
    r_rm3 = app.handle(
        "POST",
        "/api/cockpit/roster/seat/remove",
        json.dumps({"station_id": "station_coder_3"}).encode("utf-8"),
    )
    assert r_rm3.status == 200
    assert len(r_rm3.json()["roster"]["worker_pools"]["coder"]) == 2

    # 5. Native folder picker & fallback directory browser APIs work cleanly
    r_pick = app.handle("POST", "/api/workspace/pick", b"{}")
    assert r_pick.status == 200
    assert r_pick.json()["workspace_root"] == str(picked_dir)

    r_browse = app.handle("GET", f"/api/workspace/browse?path={picked_dir}")
    assert r_browse.status == 200
    assert any(d["name"] == "sub_a" for d in r_browse.json()["directories"])
