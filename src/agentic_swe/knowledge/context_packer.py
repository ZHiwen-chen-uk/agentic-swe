"""Verbatim ContextRefs unpacker and role-scoped ContextPacket builder.

Design invariant (ARCHITECTURE_v2.md §2.3):
Upper layers (Architect) pass ONLY reference IDs (`wiki_sections`, `rag_ids`,
`reuse_symbols`, `file_slices`). The orchestrator resolves and slices the **verbatim**
source text directly into a `ContextPacket` for downstream roles (Coder / Tester),
preventing paraphrasing distortion while enforcing role-scoped knowledge boundaries.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.core.state import ContextRefs, FileSliceRef, TaskNode
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.mcp.protocol import parse_mcp_resource_ref
from agentic_swe.tools.schemas import (
    DEFAULT_READ_DENYLIST,
    DEFAULT_SKIP_DIRS,
    is_excluded_dir_name,
    is_path_read_denied,
)
from agentic_swe.tools.scrubber import scrub_secrets

logger = logging.getLogger(__name__)

SliceKind = Literal[
    "wiki_section",
    "rag_entry",
    "mcp_resource",
    "reuse_symbol",
    "file_slice",
    "error_rag",
    "repo_map",
]

_SKIP_DIRS = DEFAULT_SKIP_DIRS

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _normalize_rel_posix(rel: Path | str) -> str:
    return PurePosixPath(str(rel).replace("\\", "/")).as_posix().removeprefix("./")


def _slugify(text: str) -> str:
    lowered = text.strip().lower()
    lowered = re.sub(r"[^\w\s-]", "", lowered, flags=re.UNICODE)
    lowered = re.sub(r"[\s_]+", "-", lowered)
    return lowered.strip("-")


def _is_denied(rel_posix: str, denylist: list[str]) -> bool:
    return is_path_read_denied(rel_posix, denylist)


# === Wiki Section Verbatim Repository ===


class WikiSection(BaseModel):
    """Single verbatim Markdown section addressable by file/heading/slug."""

    file_name: str
    source_path: str
    heading: str
    slug: str
    level: int
    content: str


class WikiRepository:
    """Indexes Markdown files from project/global wiki directories for verbatim section slicing."""

    def __init__(self, wiki_dirs: list[Path] | None = None) -> None:
        self.wiki_dirs: list[Path] = [Path(d).resolve() for d in (wiki_dirs or [])]

    def _iter_markdown_files(self) -> list[Path]:
        files: list[Path] = []
        seen: set[Path] = set()
        for wdir in self.wiki_dirs:
            if not wdir.is_dir():
                continue
            for root_dir, dirs, filenames in os.walk(wdir):
                dirs[:] = sorted(d for d in dirs if not is_excluded_dir_name(d))
                for fname in sorted(filenames):
                    if not fname.lower().endswith(".md"):
                        continue
                    fpath = (Path(root_dir) / fname).resolve()
                    if fpath not in seen:
                        seen.add(fpath)
                        files.append(fpath)
        return files

    @staticmethod
    def _parse_markdown_sections(fpath: Path) -> list[WikiSection]:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []

        lines = text.splitlines()
        headings: list[tuple[int, int, str]] = []
        for idx, line in enumerate(lines):
            m = _HEADING_RE.match(line)
            if m:
                headings.append((idx, len(m.group(1)), m.group(2).strip()))

        sections: list[WikiSection] = []
        for h_i, (start_idx, level, title) in enumerate(headings):
            end_idx = len(lines)
            for nxt_start, nxt_level, _ in headings[h_i + 1 :]:
                if nxt_level <= level:
                    end_idx = nxt_start
                    break
            verbatim = "\n".join(lines[start_idx:end_idx]).strip()
            sections.append(
                WikiSection(
                    file_name=fpath.name,
                    source_path=str(fpath),
                    heading=title,
                    slug=_slugify(title),
                    level=level,
                    content=verbatim,
                )
            )
        return sections

    def list_index(self, max_entries: int = 60) -> list[str]:
        """Return addressable section IDs (e.g. 'file.md#Heading') for Architect discovery."""
        entries: list[str] = []
        for fpath in self._iter_markdown_files():
            for sec in self._parse_markdown_sections(fpath):
                entries.append(f"{sec.file_name}#{sec.heading}")
                if len(entries) >= max_entries:
                    return entries
        return entries

    def resolve(self, ref: str) -> WikiSection | None:
        """Resolve a wiki reference into its verbatim Markdown section."""
        cleaned = ref.strip()
        if not cleaned:
            return None

        target_file: str | None = None
        target_heading: str | None = None
        if "#" in cleaned:
            f_part, h_part = cleaned.split("#", 1)
            target_file = f_part.strip().lower() or None
            target_heading = h_part.strip()
        else:
            target_heading = cleaned

        target_slug = _slugify(target_heading) if target_heading else ""
        target_low = (target_heading or "").lower()

        md_files = self._iter_markdown_files()

        # Pass 1: match heading within optional file scope
        for fpath in md_files:
            fname_low = fpath.name.lower()
            stem_low = fpath.stem.lower()
            if target_file is not None and target_file not in (fname_low, stem_low):
                continue
            for sec in self._parse_markdown_sections(fpath):
                if (
                    sec.heading.lower() == target_low
                    or (target_slug and sec.slug == target_slug)
                    or f"{fname_low}#{sec.heading.lower()}" == cleaned.lower()
                    or f"{fname_low}#{sec.slug}" == cleaned.lower()
                ):
                    return sec

        # Pass 2: if no '#' was given, allow matching a whole markdown file by name or stem
        if "#" not in cleaned:
            for fpath in md_files:
                if target_low in (fpath.name.lower(), fpath.stem.lower()):
                    try:
                        full_text = fpath.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        continue
                    return WikiSection(
                        file_name=fpath.name,
                        source_path=str(fpath),
                        heading=fpath.stem,
                        slug=_slugify(fpath.stem),
                        level=1,
                        content=full_text,
                    )

        return None


# === RAG Store Abstraction (Phase 2 keyword/ID lookup -> Phase 4 Vector RAG) ===


class RAGEntry(BaseModel):
    """Single cold-experience or historical pitfall entry."""

    id: str
    title: str = ""
    content: str
    tags: list[str] = Field(default_factory=list)
    source: str = ""
    commit_sha: str | None = None


class BaseRAGStore(ABC):
    """Pluggable store protocol upgraded to vector embeddings in Phase 4."""

    @abstractmethod
    def get_by_id(self, rag_id: str) -> RAGEntry | None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, *, top_k: int = 3) -> list[RAGEntry]:
        raise NotImplementedError


class InMemoryRAGStore(BaseRAGStore):
    """Deterministic in-memory RAG store supporting exact ID fetch and token overlap search."""

    def __init__(self, entries: list[RAGEntry] | None = None) -> None:
        self._entries: dict[str, RAGEntry] = {}
        for entry in entries or []:
            self._entries[entry.id] = entry

    def add(self, entry: RAGEntry) -> None:
        self._entries[entry.id] = entry

    def get_by_id(self, rag_id: str) -> RAGEntry | None:
        return self._entries.get(rag_id)

    def all_entries(self) -> list[RAGEntry]:
        return list(self._entries.values())

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        latin = set(re.findall(r"[a-zA-Z0-9_]{3,}", text.lower()))
        cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", text)
        cjk_bigrams = {
            run[i : i + 2] for run in cjk_runs for i in range(max(1, len(run) - 1))
        }
        return latin | cjk_bigrams

    def search(self, query: str, *, top_k: int = 3) -> list[RAGEntry]:
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []
        scored: list[tuple[int, str, RAGEntry]] = []
        for entry in self._entries.values():
            haystack = " ".join([entry.id, entry.title, entry.content, *entry.tags])
            e_tokens = self._tokenize(haystack)
            overlap = len(q_tokens & e_tokens)
            if overlap > 0:
                scored.append((overlap, entry.id, entry))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


class JsonlRAGStore(InMemoryRAGStore):
    """File-backed JSONL RAG store for lightweight local persistence."""

    def __init__(self, jsonl_path: str | Path) -> None:
        super().__init__()
        self.jsonl_path = Path(jsonl_path)
        if self.jsonl_path.is_file():
            for line in self.jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    entry = RAGEntry.model_validate_json(stripped)
                    self._entries[entry.id] = entry
                except (ValidationError, ValueError):
                    logger.debug("Skipping malformed JSONL RAG line in %s.", self.jsonl_path)


# === Verbatim AST Symbol & File Slicer ===


class SymbolExtractor:
    """Safely slices verbatim symbol definitions or interfaces from workspace source files."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        read_denylist: list[str] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.read_denylist = list(read_denylist if read_denylist is not None else DEFAULT_READ_DENYLIST)

    def _safe_resolve(self, rel_path: str) -> tuple[Path, str] | None:
        if not rel_path or "\x00" in rel_path:
            return None
        candidate = Path(rel_path)
        resolved = (
            candidate.resolve(strict=False)
            if candidate.is_absolute()
            else (self.workspace_root / candidate).resolve(strict=False)
        )
        if not resolved.is_relative_to(self.workspace_root):
            return None
        rel_posix = _normalize_rel_posix(resolved.relative_to(self.workspace_root))
        if _is_denied(rel_posix, self.read_denylist):
            return None
        if not resolved.is_file():
            return None
        return resolved, rel_posix

    @staticmethod
    def _node_start_line(node: ast.AST) -> int:
        lineno = getattr(node, "lineno", 1)
        decs = getattr(node, "decorator_list", [])
        if decs:
            return min(lineno, *(getattr(d, "lineno", lineno) for d in decs))
        return lineno

    @staticmethod
    def _extract_func_interface_lines(
        lines: list[str],
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> list[str]:
        """Extract verbatim decorators + signature header + docstring (if any) without body."""
        start = SymbolExtractor._node_start_line(node)
        first_body_line = node.body[0].lineno if node.body else (node.end_lineno or node.lineno) + 1
        header_end = max(node.lineno, first_body_line - 1)
        out = list(lines[start - 1 : header_end])

        # Include verbatim docstring if the first statement is a string literal
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            doc_node = node.body[0]
            doc_start = doc_node.lineno
            doc_end = doc_node.end_lineno or doc_start
            out.extend(lines[doc_start - 1 : doc_end])
        indent = " " * (node.col_offset + 4)
        out.append(f"{indent}...")
        return out

    @staticmethod
    def _extract_class_interface_lines(lines: list[str], node: ast.ClassDef) -> list[str]:
        """Extract verbatim class header, docstring, field annotations, and public method signatures."""
        start = SymbolExtractor._node_start_line(node)
        first_body_line = node.body[0].lineno if node.body else (node.end_lineno or node.lineno) + 1
        header_end = max(node.lineno, first_body_line - 1)
        out = list(lines[start - 1 : header_end])

        for stmt in node.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ) or isinstance(stmt, ast.AnnAssign):
                out.extend(lines[stmt.lineno - 1 : (stmt.end_lineno or stmt.lineno)])
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                stmt.name == "__init__" or not stmt.name.startswith("_")
            ):
                out.extend(SymbolExtractor._extract_func_interface_lines(lines, stmt))
        return out

    def _slice_python_symbol(
        self,
        resolved: Path,
        rel_posix: str,
        symbol_name: str,
        *,
        interface_only: bool,
    ) -> tuple[str, str] | None:
        try:
            raw_bytes = resolved.read_bytes()
            if b"\x00" in raw_bytes[:4096]:
                return None
            source = raw_bytes.decode("utf-8", errors="replace")
            tree = ast.parse(source, filename=rel_posix)
        except (OSError, SyntaxError):
            return None

        lines = source.splitlines()
        parts = symbol_name.split(".")
        target_node: ast.AST | None = None

        if len(parts) == 1:
            for stmt in tree.body:
                if (
                    isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and stmt.name == parts[0]
                ):
                    target_node = stmt
                    break
        elif len(parts) == 2:
            cls_name, member_name = parts
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                    for sub in stmt.body:
                        if (
                            isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and sub.name == member_name
                        ):
                            target_node = sub
                            break
                    break

        if target_node is None:
            return None

        start = self._node_start_line(target_node)
        end = getattr(target_node, "end_lineno", start) or start

        if interface_only:
            if isinstance(target_node, ast.ClassDef):
                body = "\n".join(self._extract_class_interface_lines(lines, target_node))
            elif isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = "\n".join(self._extract_func_interface_lines(lines, target_node))
            else:
                body = "\n".join(lines[start - 1 : end])
            header = f"# Source: {rel_posix} (interface slice, lines {start}-{end})"
            return rel_posix, f"{header}\n{body}"

        numbered = [f"{i + 1:>5} | {lines[i]}" for i in range(start - 1, min(end, len(lines)))]
        header = f"# Source: {rel_posix} (lines {start}-{end})"
        return rel_posix, header + "\n" + "\n".join(numbered)

    def _slice_regex_symbol(
        self,
        resolved: Path,
        rel_posix: str,
        symbol_name: str,
    ) -> tuple[str, str] | None:
        try:
            raw_bytes = resolved.read_bytes()
            if b"\x00" in raw_bytes[:4096]:
                return None
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        except OSError:
            return None

        leaf = symbol_name.split(".")[-1]
        pat = re.compile(rf"\b(?:def|class|function|interface|struct|fn|const|let)\s+{re.escape(leaf)}\b")
        for idx, line in enumerate(lines):
            if pat.search(line):
                end = min(len(lines), idx + 35)
                numbered = [f"{i + 1:>5} | {lines[i]}" for i in range(idx, end)]
                header = f"# Source: {rel_posix} (lines {idx + 1}-{end})"
                return rel_posix, header + "\n" + "\n".join(numbered)
        return None

    def extract(self, symbol_ref: str, *, interface_only: bool = False) -> tuple[str, str] | None:
        """Resolve 'path::Symbol' or bare 'Symbol' into (rel_posix, verbatim_snippet)."""
        cleaned = symbol_ref.strip()
        if not cleaned:
            return None

        if "::" in cleaned:
            rel_path, sym_name = cleaned.split("::", 1)
            resolved_pair = self._safe_resolve(rel_path.strip())
            if resolved_pair is None:
                return None
            resolved, rel_posix = resolved_pair
            if resolved.suffix == ".py":
                return self._slice_python_symbol(
                    resolved, rel_posix, sym_name.strip(), interface_only=interface_only
                )
            return self._slice_regex_symbol(resolved, rel_posix, sym_name.strip())

        # Bare symbol lookup: search Python files under src/ first, then workspace
        search_root = self.workspace_root / "src"
        if not search_root.is_dir():
            search_root = self.workspace_root

        for root_dir, dirs, filenames in os.walk(search_root):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                fpath = (Path(root_dir) / fname).resolve()
                if not fpath.is_relative_to(self.workspace_root):
                    continue
                rel_posix = _normalize_rel_posix(fpath.relative_to(self.workspace_root))
                if _is_denied(rel_posix, self.read_denylist):
                    continue
                hit = self._slice_python_symbol(
                    fpath, rel_posix, cleaned, interface_only=interface_only
                )
                if hit is not None:
                    return hit
        return None

    def extract_file_slice(self, slice_ref: FileSliceRef) -> tuple[str, str] | None:
        """Extract exact 1-based inclusive line range verbatim from a workspace file."""
        resolved_pair = self._safe_resolve(slice_ref.path)
        if resolved_pair is None:
            return None
        resolved, rel_posix = resolved_pair
        if slice_ref.end_line < slice_ref.start_line:
            return None
        try:
            raw_bytes = resolved.read_bytes()
            if b"\x00" in raw_bytes[:4096]:
                return None
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        except OSError:
            return None

        start_idx = max(0, slice_ref.start_line - 1)
        end_idx = min(len(lines), min(slice_ref.end_line, slice_ref.start_line + 399))
        numbered = [f"{i + 1:>5} | {lines[i]}" for i in range(start_idx, end_idx)]
        reason_note = f" — {slice_ref.reason}" if slice_ref.reason else ""
        header = f"# File: {rel_posix} (lines {slice_ref.start_line}-{end_idx} of {len(lines)}){reason_note}"
        return rel_posix, header + "\n" + "\n".join(numbered)


# === ContextPacket & Role-Scoped ContextPacker ===


class ContextSlice(BaseModel):
    """Single verbatim knowledge slice packed into a ContextPacket."""

    kind: SliceKind
    ref_id: str
    source_path: str
    content: str
    truncated: bool = False
    char_count: int = 0


class ContextPacket(BaseModel):
    """Role-scoped bundle of verbatim slices injected into Layer 2 (Task Snapshot)."""

    role: str
    node_id: str
    slices: list[ContextSlice] = Field(default_factory=list)
    unresolved_refs: list[str] = Field(default_factory=list)
    total_chars: int = 0
    budget_chars: int = 24_000

    def render_prompt_block(self) -> str:
        """Render all verbatim slices cleanly for injection into an agent's Task Snapshot."""
        if not self.slices and not self.unresolved_refs:
            return "(No external context slices referenced for this node.)"

        blocks: list[str] = [
            (
                f"## ContextPacket (role={self.role}, node={self.node_id}, "
                f"slices={len(self.slices)}, chars={self.total_chars}/{self.budget_chars})"
            ),
            "All snippets below are verbatim ground-truth slices extracted by the orchestrator.",
        ]
        for sl in self.slices:
            blocks.append(
                f"\n### [{sl.kind}] `{sl.ref_id}` (source: `{sl.source_path}`)\n"
                f"```\n{sl.content}\n```"
            )
        if self.unresolved_refs:
            blocks.append(
                "\n### Unresolved ContextRefs\n"
                + "\n".join(f"- {ref}" for ref in self.unresolved_refs)
            )
        return "\n".join(blocks)


class ContextPacker:
    """Resolves ContextRefs + must_reuse into role-scoped verbatim ContextPackets."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        wiki_dirs: list[Path] | None = None,
        rag_store: BaseRAGStore | None = None,
        read_denylist: list[str] | None = None,
        role_default_wiki_sections: dict[str, list[str]] | None = None,
        extra_secrets: list[str] | None = None,
        mcp_bridge: Any = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        default_wiki_dirs = [self.workspace_root / "wiki", self.workspace_root / "docs"]
        self.wiki_repo = WikiRepository(wiki_dirs if wiki_dirs is not None else default_wiki_dirs)
        self.rag_store = rag_store or InMemoryRAGStore()
        self.symbol_extractor = SymbolExtractor(
            self.workspace_root, read_denylist=read_denylist
        )
        self.repo_map_builder = RepoMapBuilder(
            self.workspace_root, read_denylist=read_denylist
        )
        self.role_default_wiki_sections = role_default_wiki_sections or {}
        self.extra_secrets = list(extra_secrets or [])
        self.mcp_bridge = mcp_bridge

    def list_mcp_resources_index(
        self, *, role: str = "architect", max_entries: int = 40
    ) -> list[str]:
        """Return addressable `server::uri` entries when an MCPToolBridge is attached."""
        if self.mcp_bridge is None:
            return []
        res: list[str] = self.mcp_bridge.list_resource_index(role=role, max_entries=max_entries)
        return res

    def known_mcp_server_aliases(self) -> set[str] | None:
        """Return configured enabled MCP server aliases, or `None` when no bridge is attached."""
        if self.mcp_bridge is None:
            return None
        return {
            alias
            for alias, cfg in self.mcp_bridge.registry.servers.items()
            if cfg.enabled
        }

    def pack(
        self,
        *,
        role: str,
        node_id: str,
        context_refs: ContextRefs,
        must_reuse: list[str] | None = None,
        seed_files: list[str] | None = None,
        include_repo_map: bool = False,
        repo_map_budget_chars: int | None = None,
        error_query: str | None = None,
        budget_chars: int | None = None,
    ) -> ContextPacket:
        """Assemble a scrubbed, budget-bounded verbatim ContextPacket for a role."""
        effective_budget = (
            budget_chars
            if budget_chars is not None
            else (16_000 if role == "tester" else 24_000)
        )
        interface_only = role in ("tester", "architect", "critic")

        slices: list[ContextSlice] = []
        unresolved: list[str] = []
        used_chars = 0

        def _append_slice(kind: SliceKind, ref_id: str, source_path: str, raw_text: str) -> None:
            nonlocal used_chars
            remaining = effective_budget - used_chars
            if remaining <= 80:
                unresolved.append(f"{kind}:{ref_id} (budget exhausted)")
                return
            scrubbed = scrub_secrets(
                raw_text,
                extra_secrets=self.extra_secrets,
                scrub_generic_kv=False,
            ).strip()
            truncated = False
            if len(scrubbed) > remaining:
                cut = max(40, remaining - 64)
                scrubbed = (
                    scrubbed[:cut].rstrip()
                    + f"\n... [TRUNCATED verbatim slice: {len(scrubbed) - cut} chars omitted]"
                )
                truncated = True
            slices.append(
                ContextSlice(
                    kind=kind,
                    ref_id=ref_id,
                    source_path=source_path,
                    content=scrubbed,
                    truncated=truncated,
                    char_count=len(scrubbed),
                )
            )
            used_chars += len(scrubbed)

        # 1. Role baseline + Architect-referenced Wiki sections (verbatim)
        wiki_refs: list[str] = []
        seen_wiki: set[str] = set()
        for ref in [*self.role_default_wiki_sections.get(role, []), *context_refs.wiki_sections]:
            if ref not in seen_wiki:
                seen_wiki.add(ref)
                wiki_refs.append(ref)

        for ref in wiki_refs:
            sec = self.wiki_repo.resolve(ref)
            if sec is None:
                unresolved.append(f"wiki:{ref}")
            else:
                _append_slice("wiki_section", ref, sec.file_name, sec.content)

        # 2. Must-reuse + ContextRefs reuse_symbols (verbatim AST slice, role-scoped)
        symbol_refs: list[str] = []
        seen_sym: set[str] = set()
        for ref in [*(must_reuse or []), *context_refs.reuse_symbols]:
            if ref not in seen_sym:
                seen_sym.add(ref)
                symbol_refs.append(ref)

        for ref in symbol_refs:
            hit = self.symbol_extractor.extract(ref, interface_only=interface_only)
            if hit is None:
                unresolved.append(f"symbol:{ref}")
            else:
                rel_posix, snippet = hit
                _append_slice("reuse_symbol", ref, rel_posix, snippet)

        # 3. Explicit verbatim file slices
        for fref in context_refs.file_slices:
            hit = self.symbol_extractor.extract_file_slice(fref)
            ref_label = f"{fref.path}:{fref.start_line}-{fref.end_line}"
            if hit is None:
                unresolved.append(f"file_slice:{ref_label}")
            else:
                rel_posix, snippet = hit
                _append_slice("file_slice", ref_label, rel_posix, snippet)

        # 4. Referenced RAG entries by ID
        seen_rag_ids: set[str] = set()
        for rag_id in context_refs.rag_ids:
            if rag_id in seen_rag_ids:
                continue
            seen_rag_ids.add(rag_id)
            entry = self.rag_store.get_by_id(rag_id)
            if entry is None:
                unresolved.append(f"rag:{rag_id}")
            else:
                body = f"# {entry.title}\n{entry.content}" if entry.title else entry.content
                _append_slice("rag_entry", rag_id, entry.source or rag_id, body)

        # 4b. Referenced external MCP resources (`<server_alias>::<resource_uri>`)
        seen_mcp_refs: set[str] = set()
        for raw_mcp_ref in context_refs.mcp_resources:
            cleaned_mcp = raw_mcp_ref.strip()
            if not cleaned_mcp or cleaned_mcp in seen_mcp_refs:
                continue
            seen_mcp_refs.add(cleaned_mcp)
            parsed_mcp = parse_mcp_resource_ref(cleaned_mcp)
            if parsed_mcp is None or self.mcp_bridge is None:
                unresolved.append(f"mcp:{cleaned_mcp}")
                continue
            srv_alias, res_uri = parsed_mcp
            hit_mcp = self.mcp_bridge.read_resource(srv_alias, res_uri, role=role)
            if hit_mcp is None and " (" in res_uri and res_uri.endswith(")"):
                # Tolerate Architect copying `server::uri (Human Label)` from resource index
                stripped_uri = res_uri.rsplit(" (", 1)[0].strip()
                hit_mcp = self.mcp_bridge.read_resource(srv_alias, stripped_uri, role=role)
            if hit_mcp is None:
                unresolved.append(f"mcp:{cleaned_mcp}")
            else:
                src_label, mcp_text = hit_mcp
                _append_slice("mcp_resource", cleaned_mcp, src_label, mcp_text)

        # 5. Optional role-scoped 1~2 hop AST Repo Map slice
        if include_repo_map:
            remaining_for_map = max(0, effective_budget - used_chars)
            map_budget = min(
                repo_map_budget_chars or (6_000 if role == "tester" else 8_000),
                remaining_for_map,
            )
            if map_budget >= 200:
                rmap = self.repo_map_builder.build_for_role(
                    role,
                    seed_files=seed_files,
                    must_reuse=must_reuse,
                    max_hops=2,
                    budget_chars=map_budget,
                )
                if rmap.included_files:
                    _append_slice("repo_map", f"repo_map:{role}", rmap.backend, rmap.content)

        # 6. Error-triggered RAG reverse lookup (especially helpful on Coder fix rounds)
        if error_query:
            for entry in self.rag_store.search(error_query, top_k=2):
                if entry.id in seen_rag_ids:
                    continue
                seen_rag_ids.add(entry.id)
                body = f"# {entry.title}\n{entry.content}" if entry.title else entry.content
                _append_slice("error_rag", entry.id, entry.source or entry.id, body)

        return ContextPacket(
            role=role,
            node_id=node_id,
            slices=slices,
            unresolved_refs=unresolved,
            total_chars=used_chars,
            budget_chars=effective_budget,
        )

    def pack_for_node(
        self,
        *,
        role: str,
        node: TaskNode,
        error_query: str | None = None,
        include_repo_map: bool = False,
        budget_chars: int | None = None,
    ) -> ContextPacket:
        """Convenience helper unpacking a TaskNode's context_refs and must_reuse."""
        return self.pack(
            role=role,
            node_id=node.id,
            context_refs=node.context_refs,
            must_reuse=node.must_reuse,
            seed_files=list(node.target_files),
            include_repo_map=include_repo_map,
            error_query=error_query,
            budget_chars=budget_chars,
        )
