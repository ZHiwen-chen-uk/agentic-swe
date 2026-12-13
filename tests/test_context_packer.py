"""Tests for ContextRefs verbatim slicing and role-scoped ContextPacket assembly."""

from __future__ import annotations

from pathlib import Path

from agentic_swe.core.state import ContextRefs, FileSliceRef
from agentic_swe.knowledge.context_packer import (
    ContextPacker,
    InMemoryRAGStore,
    JsonlRAGStore,
    RAGEntry,
)


def _setup_workspace(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "secrets").mkdir()

    (tmp_path / "src" / "math_ops.py").write_text(
        '"""Math helpers."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Return sum of two ints."""\n'
        "    secret_impl_marker = a + b\n"
        "    return secret_impl_marker\n\n"
        "class Calculator:\n"
        '    """Stateful calculator."""\n\n'
        "    precision: int = 2\n\n"
        "    def __init__(self, scale: int = 1) -> None:\n"
        '        """Initialize calculator."""\n'
        "        self._scale = scale\n\n"
        "    def multiply(self, x: int, y: int) -> int:\n"
        '        """Multiply with scale."""\n'
        "        internal_calc_token = x * y * self._scale\n"
        "        return internal_calc_token\n\n"
        "    def _private_helper(self) -> int:\n"
        "        return 999\n",
        encoding="utf-8",
    )

    (tmp_path / "docs" / "guidelines.md").write_text(
        "# Project Guidelines\n\n"
        "## Coding Standards\n"
        "- Always preserve type annotations.\n"
        "- Never swallow exceptions silently.\n\n"
        "## Testing Standards\n"
        "- Test boundary inputs and error cases.\n"
        "- Never weaken assertions.\n",
        encoding="utf-8",
    )

    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmn", encoding="utf-8"
    )
    (tmp_path / "secrets" / "token.key").write_text("PRIVATE_KEY_MATERIAL", encoding="utf-8")
    return tmp_path


def test_context_packer_verbatim_wiki_ast_role_scoping_and_rag(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    rag_store = InMemoryRAGStore(
        [
            RAGEntry(
                id="rag-win-01",
                title="Windows Path Pitfall",
                content="Always normalize path separators to POSIX before comparing.",
                tags=["windows", "path"],
                source="rag/pitfalls.jsonl",
            ),
            RAGEntry(
                id="rag-zdiv-02",
                title="ZeroDivision Guard",
                content="Check denominator == 0 before dividing to avoid ZeroDivisionError.",
                tags=["ZeroDivisionError", "math"],
            ),
        ]
    )

    packer = ContextPacker(
        ws,
        rag_store=rag_store,
        role_default_wiki_sections={
            "coder": ["guidelines.md#Coding Standards"],
            "tester": ["guidelines.md#Testing Standards"],
        },
    )

    refs = ContextRefs(
        wiki_sections=["guidelines.md#Coding Standards"],
        rag_ids=["rag-win-01"],
        reuse_symbols=["src/math_ops.py::Calculator"],
        file_slices=[
            FileSliceRef(path="src/math_ops.py", start_line=1, end_line=6, reason="add helper")
        ],
    )

    # 1. Coder gets FULL verbatim AST implementation + error-triggered RAG reverse lookup
    coder_pkt = packer.pack(
        role="coder",
        node_id="n1",
        context_refs=refs,
        must_reuse=["src/math_ops.py::add"],
        error_query="ZeroDivisionError division by zero",
    )
    assert not coder_pkt.unresolved_refs
    coder_rendered = coder_pkt.render_prompt_block()
    assert "Always preserve type annotations." in coder_rendered
    assert "secret_impl_marker = a + b" in coder_rendered
    assert "internal_calc_token = x * y * self._scale" in coder_rendered
    assert "Always normalize path separators" in coder_rendered
    assert "ZeroDivision Guard" in coder_rendered  # error-triggered RAG hit!

    # 2. Tester gets INTERFACE-ONLY verbatim AST slice (signatures + docstrings, NO private bodies!)
    tester_pkt = packer.pack(
        role="tester",
        node_id="n1",
        context_refs=ContextRefs(
            reuse_symbols=["src/math_ops.py::Calculator", "src/math_ops.py::add"]
        ),
    )
    tester_rendered = tester_pkt.render_prompt_block()
    assert "Never weaken assertions." in tester_rendered  # tester role default wiki
    assert "def multiply(self, x: int, y: int) -> int:" in tester_rendered
    assert "Multiply with scale." in tester_rendered
    assert "precision: int = 2" in tester_rendered
    assert "internal_calc_token" not in tester_rendered
    assert "_private_helper" not in tester_rendered
    assert "secret_impl_marker" not in tester_rendered


def test_context_packer_blocks_denylist_traversal_and_enforces_budget(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    outside = tmp_path.parent / "outside_secret.py"
    outside.write_text("SECRET = 'top-secret'\n", encoding="utf-8")

    # Also test JsonlRAGStore loading
    jsonl_path = tmp_path / "rag.jsonl"
    jsonl_path.write_text(
        RAGEntry(
            id="rag-leak",
            title="Leak test",
            content="Do not leak sk-ant-secretvalue999999999999999999 in prompts",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    packer = ContextPacker(ws, rag_store=JsonlRAGStore(jsonl_path))
    refs = ContextRefs(
        wiki_sections=["nonexistent#section"],
        rag_ids=["rag-leak", "rag-missing"],
        reuse_symbols=["../outside_secret.py::SECRET", ".env::OPENAI_API_KEY"],
        file_slices=[
            FileSliceRef(path=".env", start_line=1, end_line=5),
            FileSliceRef(path="secrets/token.key", start_line=1, end_line=5),
            FileSliceRef(path="../outside_secret.py", start_line=1, end_line=5),
        ],
    )
    pkt = packer.pack(role="coder", node_id="n_sec", context_refs=refs)
    rendered = pkt.render_prompt_block()

    assert "PRIVATE_KEY_MATERIAL" not in rendered
    assert "top-secret" not in rendered
    assert "sk-proj-123456" not in rendered
    assert "sk-ant-secretvalue" not in rendered
    assert "[REDACTED:ANTHROPIC_KEY]" in rendered
    assert any("wiki:nonexistent#section" in u for u in pkt.unresolved_refs)
    assert any("rag:rag-missing" in u for u in pkt.unresolved_refs)
    assert any("file_slice:.env" in u for u in pkt.unresolved_refs)

    # Budget truncation preserves verbatim head + explicit truncation marker
    tight = packer.pack(
        role="coder",
        node_id="n_budget",
        context_refs=ContextRefs(reuse_symbols=["src/math_ops.py::Calculator"]),
        budget_chars=180,
    )
    assert len(tight.slices) == 1
    assert tight.slices[0].truncated is True
    assert "[TRUNCATED verbatim slice" in tight.slices[0].content
