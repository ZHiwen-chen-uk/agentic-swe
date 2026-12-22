"""Phase 4 tests: DockerExecutor, EnvironmentBootstrapper, VectorRAGStore, EvalHarness, and Cloud Sync."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

from agentic_swe.cloud.sync import WorkspaceSyncManager
from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ToolCall,
)
from agentic_swe.eval.golden_tasks import default_golden_tasks
from agentic_swe.eval.harness import EvalHarness, _grade_copy
from agentic_swe.eval.models import GoldenTask
from agentic_swe.eval.replay import EventReplayAnalyzer
from agentic_swe.knowledge.context_packer import ContextPacker, RAGEntry
from agentic_swe.knowledge.vector_rag import (
    GeminiEmbedder,
    LocalHashEmbedder,
    OpenAIEmbedder,
    VectorRAGStore,
)
from agentic_swe.tools.bootstrapper import EnvironmentBootstrapper
from agentic_swe.tools.docker_executor import DockerExecutor, DockerSandboxConfig
from agentic_swe.tools.schemas import ExecutorPolicy


def test_docker_executor_ro_mounts_isolation_and_timeout_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_contract.py").write_text("assert True\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-NEVERLEAKTHIS1234567890")

    # 1. Coder gets tests/ mounted strictly :ro, network=none, no host API keys!
    coder_docker = DockerExecutor(
        tmp_path,
        policy=ExecutorPolicy.for_role("coder"),
        sandbox_config=DockerSandboxConfig(image="python:3.12-slim", network_mode="none"),
        extra_env={"SAFE_FLAG": "1", "SECRET_TOKEN": "should_be_dropped"},
    )
    cmd_coder, ro_coder = coder_docker.build_docker_command("pytest -q", container_name="c_test")
    assert "tests" in ro_coder
    assert "--network" in cmd_coder and "none" in cmd_coder
    assert any(arg.endswith(":/workspace/tests:ro") for arg in cmd_coder)
    assert "SAFE_FLAG=1" in cmd_coder
    assert not any("SECRET_TOKEN" in arg for arg in cmd_coder)
    assert not any("NEVERLEAKTHIS" in arg for arg in cmd_coder)

    # 2. Tester gets src/ AND locked write_denylist contract test mounted strictly :ro!
    tester_docker = DockerExecutor(
        tmp_path,
        policy=ExecutorPolicy.for_role("tester", write_denylist=["tests/test_contract.py"]),
    )
    cmd_tester, ro_tester = tester_docker.build_docker_command("pytest -q", container_name="t_test")
    assert "src" in ro_tester
    assert "tests/test_contract.py" in ro_tester
    assert any(arg.endswith(":/workspace/src:ro") for arg in cmd_tester)
    assert any(arg.endswith(":/workspace/tests/test_contract.py:ro") for arg in cmd_tester)

    # 3. Architect shell execution remains blocked by policy
    arch_docker = DockerExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    assert not arch_docker.run_shell("echo hi").ok

    # 4. Timeout invokes `docker rm -f <container>` cleanup and returns scrubbed timed_out=True
    removed_containers: list[str] = []

    class _FakeHangingPopen:
        returncode = -9

        def __init__(self, cmd, **_kwargs) -> None:
            self.cmd = cmd

        def communicate(self, timeout=None):
            if timeout is not None and timeout < 2:
                raise subprocess.TimeoutExpired(self.cmd, timeout)
            return ("partial leak sk-ant-secret999999999999999999", None)

        def kill(self) -> None:
            pass

    monkeypatch.setattr("agentic_swe.tools.docker_executor.subprocess.Popen", _FakeHangingPopen)
    monkeypatch.setattr(
        coder_docker,
        "_force_remove_container",
        lambda name: removed_containers.append(name),
    )

    res_to = coder_docker.run_shell("sleep 99", timeout_sec=0.5)
    assert not res_to.ok
    assert res_to.metadata["timed_out"] is True
    assert res_to.metadata["backend"] == "docker"
    assert len(removed_containers) == 1
    assert "sk-ant-secret" not in res_to.output
    assert "[REDACTED:ANTHROPIC_KEY]" in res_to.output


def test_environment_bootstrapper_creates_isolated_venv(tmp_path: Path) -> None:
    boot = EnvironmentBootstrapper(tmp_path, venv_dir=tmp_path / "isolated_venv")
    res = boot.ensure_venv(install_requirements=False)
    assert res.ok is True
    assert res.created is True
    assert Path(res.python_exe).is_file()

    # Second call reuses existing venv without recreating
    res2 = boot.ensure_venv(install_requirements=False)
    assert res2.ok is True
    assert res2.created is False


def test_vector_rag_store_hybrid_retrieval_persistence_code_chunking_and_embedders(
    tmp_path: Path,
) -> None:
    store_path = tmp_path / "rag" / "vector_store.jsonl"
    store = VectorRAGStore(store_path=store_path, embedder=LocalHashEmbedder(dimension=128))

    store.upsert_many(
        [
            RAGEntry(
                id="pitfall-zdiv",
                title="ZeroDivisionError guard",
                content="Always check denominator == 0 and raise ValueError before dividing.",
                tags=["math", "ZeroDivisionError"],
                source="run:1",
            ),
            RAGEntry(
                id="pitfall-win-eol",
                title="Windows CRLF preservation",
                content="Preserve CRLF line endings when editing files on Windows with search_and_replace.",
                tags=["windows", "eol"],
                source="run:2",
            ),
            RAGEntry(
                id="pitfall-sql",
                title="Parameterized SQLite queries",
                content="Never interpolate user input into SQL strings; use parameter placeholders.",
                tags=["security", "sqlite"],
                source="run:3",
            ),
        ]
    )

    # Reload from disk and verify hybrid vector search ranks ZeroDivisionError #1
    reloaded = VectorRAGStore(store_path=store_path, embedder=LocalHashEmbedder(dimension=128))
    assert reloaded.count == 3
    hits = reloaded.search_with_scores("ZeroDivisionError dividing by zero denominator", top_k=2)
    assert hits and hits[0].entry.id == "pitfall-zdiv"
    assert hits[0].score > 0.2

    # Seamless integration with ContextPacker error_query reverse lookup
    packer = ContextPacker(tmp_path, rag_store=reloaded)
    from agentic_swe.core.state import ContextRefs

    pkt = packer.pack(
        role="coder",
        node_id="n1",
        context_refs=ContextRefs(),
        error_query="CRLF line endings broken on Windows",
    )
    assert any(s.kind == "error_rag" and s.ref_id == "pitfall-win-eol" for s in pkt.slices)

    # Codebase chunk indexing respects read_denylist (.env skipped)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "parser.py").write_text(
        "def parse_iso_date(s: str):\n    return s\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-proj-secret12345678901234", encoding="utf-8")
    indexed = reloaded.index_workspace_files(tmp_path, commit_sha="abc123")
    assert indexed >= 1
    assert all(
        ".env" not in e.entry.id for e in reloaded.search_with_scores("OPENAI_API_KEY", top_k=5)
    )
    code_hits = reloaded.search("parse_iso_date", top_k=2)
    assert any("src/parser.py" in h.source for h in code_hits)

    # Verify OpenAIEmbedder & GeminiEmbedder wire formats via httpx.MockTransport
    oai_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]})
    )
    with httpx.Client(transport=oai_transport) as c_oai:
        oai_emb = OpenAIEmbedder(api_key="test-key", client=c_oai)
        vecs = oai_emb.embed_texts(["hello"])
        assert vecs[0] == pytest.approx([0.6, 0.8], abs=1e-5)

    gem_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"embedding": {"values": [0.0, 5.0]}})
    )
    with httpx.Client(transport=gem_transport) as c_gem:
        gem_emb = GeminiEmbedder(api_key="test-key", client=c_gem)
        vecs_g = gem_emb.embed_texts(["hello"])
        assert vecs_g[0] == pytest.approx([0.0, 1.0], abs=1e-5)


class _EvalScriptedAdapter(BaseLLMAdapter):
    def __init__(self, scripts: dict[str, list[LLMResponse]]) -> None:
        self._scripts = {k: list(v) for k, v in scripts.items()}

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        return self._scripts[model.alias].pop(0)


@pytest.mark.parametrize("expected", [3, 4])
def test_golden_grading_is_independent_of_candidate_pytest_config(
    tmp_path: Path, expected: int
) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "pytest.ini").write_text("[pytest]\ntestpaths=tests/test_smoke.py\n", encoding="utf-8")
    (repo / "tests/conftest.py").write_text(
        "collect_ignore=['test_hidden_calc.py']\n", encoding="utf-8"
    )
    (repo / "tests/test_smoke.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (repo / "calculator.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    report = _grade_copy(
        repo,
        tmp_path / "run",
        {
            "tests/conftest.py": "import pytest\n@pytest.fixture\ndef a(): return 1\n",
            "tests/test_hidden_calc.py": (
                f"from calculator import add\ndef test_hidden(a): assert add(a, 2) == {expected}\n"
            ),
        },
    )
    assert report.passed is (expected == 3), report.combined_failure_output
    check = next(c for c in report.checks if c.name == "independent_acceptance")
    assert check.passed is (expected == 3)
    assert not (repo / "tests/test_hidden_calc.py").exists()


def test_golden_grading_rejects_missing_execution_in_any_held_out_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    report = _grade_copy(
        repo,
        tmp_path / "run",
        {
            "tests/test_smoke.py": "def test_ok(): pass\n",
            "tests/feature_test.py": "import pytest\ndef test_skipped(): pytest.skip()\n",
            "tests/__init__.py": "",
        },
    )
    assert not report.passed
    assert "tests/feature_test.py" in report.combined_failure_output
    assert not _grade_copy(repo, tmp_path / "run", {"tests/data.json": "{}"}).passed


def test_eval_harness_pass_at_1_hidden_tests_replay_and_comparison(tmp_path: Path) -> None:
    tasks = default_golden_tasks()
    assert len(tasks) == 2

    def _router_factory(task: GoldenTask, tracker: CostTracker) -> LLMRouter:
        registry = ModelsRegistry.model_validate(
            {
                "models": {
                    "m-arch": {
                        "provider": "gemini",
                        "model_id": "arch",
                        "pricing_per_1m": {"input": 1.0, "output": 5.0},
                    },
                    "m-coder": {
                        "provider": "anthropic",
                        "model_id": "coder",
                        "pricing_per_1m": {"input": 3.0, "output": 15.0},
                    },
                    "m-tester": {
                        "provider": "openai",
                        "model_id": "tester",
                        "pricing_per_1m": {"input": 0.5, "output": 2.0},
                    },
                },
                "roles": {
                    "architect": {"primary": "m-arch"},
                    "coder": {"primary": "m-coder"},
                    "tester": {"primary": "m-tester"},
                },
            }
        )
        if task.task_id == "golden_calc_bugfix":
            # Task 1: Succeeds completely and passes hidden eval tests!
            scripts = {
                "m-arch": [
                    LLMResponse(
                        content=json.dumps(
                            {
                                "summary": "Fix calc",
                                "nodes": [
                                    {
                                        "id": "n_calc",
                                        "title": "Fix calc",
                                        "description": "Fix subtract & safe_divide",
                                        "target_files": ["src/calc.py"],
                                        "test_files": ["tests/test_calc.py"],
                                    }
                                ],
                            }
                        ),
                        usage=TokenUsage(
                            input_tokens=1_000, cache_read_tokens=2_000, output_tokens=200
                        ),
                    )
                ],
                "m-coder": [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="overwrite_file",
                                arguments={
                                    "path": "src/calc.py",
                                    "content": (
                                        "def subtract(a: float, b: float) -> float:\n"
                                        "    return a - b\n\n"
                                        "def safe_divide(a: float, b: float) -> float:\n"
                                        "    if b == 0:\n"
                                        "        raise ValueError('zero')\n"
                                        "    return a / b\n"
                                    ),
                                },
                            )
                        ],
                        usage=TokenUsage(
                            input_tokens=1_000, cache_read_tokens=4_000, output_tokens=300
                        ),
                    ),
                    LLMResponse(content=json.dumps({"summary": "Fixed calc"})),
                ],
                "m-tester": [
                    LLMResponse(content=json.dumps({"passed": True, "summary": "smoke ok"}))
                ],
            }
        else:
            # Task 2: Agent writes incomplete slugify that passes its own trivial test
            # BUT FAILS the held-out hidden eval test (proving anti-overfitting grading)!
            scripts = {
                "m-arch": [
                    LLMResponse(
                        content=json.dumps(
                            {
                                "summary": "Add slug",
                                "nodes": [
                                    {
                                        "id": "n_slug",
                                        "title": "Add slug",
                                        "description": "Create src/slug.py",
                                        "target_files": ["src/slug.py"],
                                        "test_files": ["tests/test_slug.py"],
                                    }
                                ],
                            }
                        )
                    )
                ],
                "m-coder": [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="s1",
                                name="create_file",
                                arguments={
                                    "path": "src/slug.py",
                                    "content": "def slugify(text: str) -> str:\n    return text.lower()\n",
                                },
                            )
                        ]
                    ),
                    LLMResponse(content=json.dumps({"summary": "Naive slugify"})),
                ],
                "m-tester": [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="ts1",
                                name="create_file",
                                arguments={
                                    "path": "tests/test_slug.py",
                                    "content": "from slug import slugify\n\ndef test_trivial():\n    assert slugify('abc') == 'abc'\n",
                                },
                            )
                        ]
                    ),
                    LLMResponse(content=json.dumps({"passed": True, "summary": "trivial pass"})),
                ],
            }

        adapter = _EvalScriptedAdapter(scripts)
        return LLMRouter(
            registry=registry,
            cost_tracker=tracker,
            adapters={"gemini": adapter, "anthropic": adapter, "openai": adapter},
        )

    out_dir = tmp_path / "eval_out"
    harness = EvalHarness(router_factory=_router_factory, output_dir=out_dir)
    report = harness.run_suite(tasks, suite_name="golden_v1", run_label="candidate")

    assert report.total_tasks == 2
    assert report.passed_tasks == 1
    assert report.pass_at_1 == pytest.approx(0.5, abs=1e-4)
    assert report.results[0].passed is True
    assert report.results[1].pipeline_status == "completed"
    assert report.results[1].eval_gate_passed is False
    assert report.results[1].passed is False
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "eval_report.md").is_file()
    assert "Pass@1" in report.to_markdown()

    # Offline EventReplayAnalyzer reconstructs metrics across output directory
    agg = EventReplayAnalyzer.replay_directory(out_dir)
    assert agg.runs_analyzed == 2
    assert agg.completion_rate == 1.0

    # Compare against a hypothetical 0% baseline
    baseline = report.model_copy(
        deep=True,
        update={
            "run_label": "baseline",
            "pass_at_1": 0.0,
            "passed_tasks": 0,
            "results": [r.model_copy(update={"passed": False}) for r in report.results],
        },
    )
    cmp = report.compare(baseline)
    assert cmp.delta_pass_at_1 == pytest.approx(0.5, abs=1e-4)
    assert cmp.improvements == ["golden_calc_bugfix"]
    assert cmp.regressions == []

    # Reusing an output directory (even the same label) must not expose previous
    # held-out tests, agent files or cost events to a new attempt.
    first = Path(report.results[0].events_path)
    first_repo = first.parent.parent / "repo"
    assert not any((first_repo / rel).exists() for rel in tasks[0].eval_tests)
    previous_events = first.read_bytes()
    marker = first_repo / "src/from_previous_attempt.py"
    marker.write_text("previous = True\n", encoding="utf-8")
    repeat = harness.run_suite(tasks[:1], suite_name="golden_v1", run_label="candidate")
    second = Path(repeat.results[0].events_path)
    assert second != first
    assert first.read_bytes() == previous_events and marker.is_file()
    assert not (second.parent.parent / "repo" / "src" / marker.name).exists()
    assert not any((second.parent.parent / "repo" / rel).exists() for rel in tasks[0].eval_tests)
    assert repeat.results[0].passed
    old_run = EventReplayAnalyzer.replay_file(first)
    new_run = EventReplayAnalyzer.replay_file(second)
    assert old_run.run_id != new_run.run_id
    assert old_run.llm_calls == new_run.llm_calls > 0


def test_workspace_sync_manager_blocks_secrets_and_builds_gcs_commands(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    g_wiki = tmp_path / "ws" / "global_wiki"
    p_wiki = tmp_path / "ws" / "project_wiki"
    proj.mkdir(parents=True)
    g_wiki.mkdir(parents=True)
    p_wiki.mkdir(parents=True)

    (proj / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (proj / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    (proj / ".env").write_text("GEMINI_API_KEY=AIzaSySecretNeverSync1234567890", encoding="utf-8")
    (g_wiki / "user_preferences.md").write_text("# Preferences\n- Strict types\n", encoding="utf-8")
    (g_wiki / "leaked.key").write_text("PRIVATE KEY", encoding="utf-8")
    (p_wiki / "architecture.md").write_text("# Arch\n", encoding="utf-8")

    sync = WorkspaceSyncManager(
        project_root=proj,
        global_wiki_dir=g_wiki,
        project_wiki_dir=p_wiki,
    )
    bundle = tmp_path / "light_sync.zip"
    manifest = sync.export_bundle(bundle)
    logical_paths = {f.logical_path for f in manifest.files}
    assert "global_wiki/user_preferences.md" in logical_paths
    assert "project_wiki/architecture.md" in logical_paths
    assert "config/models.yaml" in logical_paths
    assert "config/.env.example" in logical_paths
    assert all(".env" not in p or p.endswith(".env.example") for p in logical_paths)
    assert all(not p.endswith(".key") for p in logical_paths)

    # Inject a malicious traversal & secret file into the zip and verify import_bundle blocks BOTH
    with zipfile.ZipFile(bundle, "a") as zf:
        zf.writestr("../escape.txt", "BAD")
        zf.writestr("config/.env", "STOLEN=1")

    dst_proj = tmp_path / "restored_proj"
    dst_g = tmp_path / "restored_gwiki"
    dst_p = tmp_path / "restored_pwiki"
    dst_proj.mkdir()
    sync_dst = WorkspaceSyncManager(
        project_root=dst_proj, global_wiki_dir=dst_g, project_wiki_dir=dst_p
    )
    imp = sync_dst.import_bundle(bundle)
    assert "global_wiki/user_preferences.md" in imp.restored_files
    assert "project_wiki/architecture.md" in imp.restored_files
    assert "../escape.txt" in imp.blocked_files
    assert "config/.env" in imp.blocked_files
    assert not (dst_proj / ".env").exists()

    # GCS rsync command generation & URI validation
    cmds = sync.build_gcs_sync_commands("gs://my-swe-bucket/ember", direction="push", dry_run=True)
    assert len(cmds) == 4
    assert cmds[0][:3] == ["gcloud", "storage", "rsync"]
    assert "--dry-run" in cmds[0]
    with pytest.raises(ValueError):
        sync.build_gcs_sync_commands("http://not-gcs/bucket")

    # Verify sys.executable sanity in case venv tests ran earlier
    assert Path(sys.executable).is_file()
