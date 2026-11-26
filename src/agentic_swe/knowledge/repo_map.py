"""Multi-language AST Repo Map with tree-sitter primary backend and AST/regex fallback.

Provides mesoscopic codebase navigation (ARCHITECTURE_v2.md §2.3):
- Parses files, classes, functions, methods, interfaces, structs, signatures, and docstrings.
- Uses `tree-sitter` (+ `tree-sitter-language-pack`) automatically when installed, with a
  high-fidelity Python `ast` + multi-language structural fallback when running zero-dependency.
- Builds an import dependency graph for 1~2 hop neighborhood pruning around target files.
- Renders role-scoped maps (`architect`/`critic` global coarse, `coder` local 1~2 hop,
  `tester` public interface layer) strictly within a character/token budget.
"""

from __future__ import annotations

import ast
import fnmatch
import importlib
import logging
import os
import re
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.tools.schemas import DEFAULT_READ_DENYLIST

logger = logging.getLogger(__name__)

SymbolKind = Literal["class", "function", "method", "interface", "struct", "type"]

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "dist",
    "build",
    ".agent_logs",
    ".agent_swe",
    "worktrees",
}

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
}


def _normalize_rel_posix(rel: Path | str) -> str:
    return PurePosixPath(str(rel).replace("\\", "/")).as_posix().removeprefix("./")


def _is_denied(rel_posix: str, denylist: list[str]) -> bool:
    if not rel_posix or rel_posix == ".":
        return False
    parts = rel_posix.split("/")
    filename = parts[-1]
    for pattern in denylist:
        pat = pattern.strip().replace("\\", "/").removeprefix("./")
        if not pat:
            continue
        if (
            fnmatch.fnmatch(rel_posix, pat)
            or fnmatch.fnmatch(filename, pat)
            or rel_posix == pat
            or rel_posix.startswith(pat.rstrip("/") + "/")
            or any(fnmatch.fnmatch(seg, pat) for seg in parts)
        ):
            return True
    return False


class SymbolInfo(BaseModel):
    """Extracted symbol signature & brief docstring metadata."""

    name: str
    kind: SymbolKind
    signature: str
    docstring: str = ""
    lineno: int = 1
    end_lineno: int = 1
    is_public: bool = True
    parent: str | None = None


class FileMapEntry(BaseModel):
    """Parsed structural summary and outgoing imports for one source file."""

    path: str
    language: str
    imports: list[str] = Field(default_factory=list)
    symbols: list[SymbolInfo] = Field(default_factory=list)
    line_count: int = 0


class RepoMapResult(BaseModel):
    """Role-scoped, budget-trimmed Repo Map ready for prompt injection or UI display."""

    backend: str
    role: str
    included_files: list[str] = Field(default_factory=list)
    total_scanned_files: int = 0
    total_chars: int = 0
    budget_chars: int = 12_000
    content: str = ""


def _try_get_tree_sitter_parser(language: str) -> Any | None:
    """Attempt to load a tree-sitter parser for `language` if optional deps are installed."""
    for pkg_name in ("tree_sitter_language_pack", "tree_sitter_languages"):
        try:
            mod = importlib.import_module(pkg_name)
            get_parser = getattr(mod, "get_parser", None)
            if callable(get_parser):
                return get_parser(language)
        except (ImportError, LookupError, ValueError, RuntimeError):
            logger.debug("tree-sitter package '%s' unavailable for '%s'", pkg_name, language)
    return None


def _first_doc_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:120]
    return ""


def _parse_python_ast(rel_posix: str, source: str) -> FileMapEntry:
    """High-fidelity Python AST extractor for imports, signatures, and docstrings."""
    lines = source.splitlines()
    imports: list[str] = []
    symbols: list[SymbolInfo] = []

    try:
        tree = ast.parse(source, filename=rel_posix)
    except SyntaxError:
        return FileMapEntry(path=rel_posix, language="python", line_count=len(lines))

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            prefix = "." * node.level
            imports.append(f"{prefix}{mod}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _extract_python_def_signature(lines, node)
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="function",
                    signature=sig,
                    docstring=_first_doc_line(ast.get_docstring(node)),
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    is_public=not node.name.startswith("_"),
                )
            )
        elif isinstance(node, ast.ClassDef):
            sig = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else f"class {node.name}:"
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="class",
                    signature=sig,
                    docstring=_first_doc_line(ast.get_docstring(node)),
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    is_public=not node.name.startswith("_"),
                )
            )
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_sig = _extract_python_def_signature(lines, sub)
                    symbols.append(
                        SymbolInfo(
                            name=sub.name,
                            kind="method",
                            signature=m_sig,
                            docstring=_first_doc_line(ast.get_docstring(sub)),
                            lineno=sub.lineno,
                            end_lineno=sub.end_lineno or sub.lineno,
                            is_public=(sub.name == "__init__" or not sub.name.startswith("_")),
                            parent=node.name,
                        )
                    )

    return FileMapEntry(
        path=rel_posix,
        language="python",
        imports=imports,
        symbols=symbols,
        line_count=len(lines),
    )


def _extract_python_def_signature(
    lines: list[str], node: ast.FunctionDef | ast.AsyncFunctionDef
) -> str:
    first_body = node.body[0].lineno if node.body else (node.end_lineno or node.lineno) + 1
    end_hdr = max(node.lineno, min(first_body - 1, node.lineno + 5))
    raw = " ".join(ln.strip() for ln in lines[node.lineno - 1 : end_hdr])
    return re.sub(r"\s+", " ", raw).strip()[:200]


def _parse_with_tree_sitter(rel_posix: str, language: str, source: str, parser: Any) -> FileMapEntry:
    """Extract top-level declarations using tree-sitter CST traversal."""
    raw_bytes = source.encode("utf-8", errors="replace")
    tree = parser.parse(raw_bytes)
    lines = source.splitlines()
    symbols: list[SymbolInfo] = []
    imports: list[str] = []

    def _node_text(n: Any) -> str:
        return raw_bytes[n.start_byte : n.end_byte].decode("utf-8", errors="replace")

    def _first_line(n: Any) -> str:
        ln_idx = n.start_point[0]
        return lines[ln_idx].strip()[:200] if 0 <= ln_idx < len(lines) else _node_text(n).splitlines()[0][:200]

    def _walk(node: Any, parent_class: str | None = None) -> None:
        ntype = node.type
        if "import" in ntype:
            txt = _node_text(node).strip()
            imports.extend(re.findall(r"""['"]([^'"]+)['"]""", txt))
            return

        kind_map: dict[str, SymbolKind] = {
            "class_definition": "class",
            "class_declaration": "class",
            "interface_declaration": "interface",
            "struct_item": "struct",
            "type_spec": "type",
            "function_definition": "method" if parent_class else "function",
            "function_declaration": "method" if parent_class else "function",
            "method_definition": "method",
            "method_declaration": "method",
            "function_item": "method" if parent_class else "function",
        }

        if ntype in kind_map:
            name_node = node.child_by_field_name("name")
            name = _node_text(name_node).strip() if name_node is not None else ""
            if name:
                kind = kind_map[ntype]
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=kind,
                        signature=_first_line(node),
                        lineno=node.start_point[0] + 1,
                        end_lineno=node.end_point[0] + 1,
                        is_public=(name == "__init__" or not name.startswith("_")),
                        parent=parent_class,
                    )
                )
                if kind == "class":
                    for child in node.children:
                        _walk(child, parent_class=name)
                    return

        for child in node.children:
            _walk(child, parent_class=parent_class)

    _walk(tree.root_node)
    return FileMapEntry(
        path=rel_posix,
        language=language,
        imports=imports,
        symbols=symbols,
        line_count=len(lines),
    )


_REGEX_IMPORT_PATTERNS = (
    re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]"""),
    re.compile(r"""^\s*import\s+['"]([^'"]+)['"]"""),
    re.compile(r"""^\s*use\s+([A-Za-z0-9_:]+)"""),
)

_REGEX_SYMBOL_PATTERNS: list[tuple[re.Pattern[str], SymbolKind]] = [
    (re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_]\w*)"), "class"),
    (re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)"), "interface"),
    (re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_]\w*)\s*="), "type"),
    (re.compile(r"^\s*(?:pub\s+)?struct\s+([A-Za-z_]\w*)"), "struct"),
    (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"), "function"),
]


def _parse_regex_fallback(rel_posix: str, language: str, source: str) -> FileMapEntry:
    lines = source.splitlines()
    imports: list[str] = []
    symbols: list[SymbolInfo] = []

    for idx, line in enumerate(lines, start=1):
        for imp_re in _REGEX_IMPORT_PATTERNS:
            m = imp_re.search(line)
            if m:
                imports.append(m.group(1))
        for sym_re, kind in _REGEX_SYMBOL_PATTERNS:
            m = sym_re.search(line)
            if m:
                name = m.group(1)
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=kind,
                        signature=line.strip()[:200],
                        lineno=idx,
                        end_lineno=idx,
                        is_public=not name.startswith("_"),
                    )
                )
                break

    return FileMapEntry(
        path=rel_posix,
        language=language,
        imports=imports,
        symbols=symbols,
        line_count=len(lines),
    )


class RepoMapBuilder:
    """Indexes workspace source files and builds dependency-pruned, role-scoped Repo Maps."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        read_denylist: list[str] | None = None,
        prefer_tree_sitter: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.read_denylist = list(
            read_denylist if read_denylist is not None else DEFAULT_READ_DENYLIST
        )
        self.prefer_tree_sitter = prefer_tree_sitter
        self._used_tree_sitter = False

    def scan(self, *, roots: list[str] | None = None) -> dict[str, FileMapEntry]:
        """Scan workspace files and return mapping of normalized POSIX path -> FileMapEntry."""
        entries: dict[str, FileMapEntry] = {}
        self._used_tree_sitter = False

        scan_bases: list[Path] = []
        if roots:
            for r in roots:
                p = (self.workspace_root / r).resolve()
                if p.is_relative_to(self.workspace_root) and p.exists():
                    scan_bases.append(p)
        else:
            scan_bases.append(self.workspace_root)

        parser_cache: dict[str, Any | None] = {}

        for base in scan_bases:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
                for fname in sorted(filenames):
                    ext = Path(fname).suffix.lower()
                    lang = _EXT_TO_LANG.get(ext)
                    if lang is None:
                        continue
                    fpath = (Path(dirpath) / fname).resolve()
                    if not fpath.is_relative_to(self.workspace_root):
                        continue
                    rel_posix = _normalize_rel_posix(fpath.relative_to(self.workspace_root))
                    if _is_denied(rel_posix, self.read_denylist):
                        continue
                    try:
                        if fpath.stat().st_size > 512_000:
                            continue
                        raw = fpath.read_bytes()
                        if b"\x00" in raw[:4096]:
                            continue
                        source = raw.decode("utf-8", errors="replace")
                    except OSError:
                        continue

                    if lang == "python":
                        # Python stdlib ast extracts exact docstrings, signatures & imports reliably
                        entries[rel_posix] = _parse_python_ast(rel_posix, source)
                    else:
                        ts_parser = None
                        if self.prefer_tree_sitter:
                            if lang not in parser_cache:
                                parser_cache[lang] = _try_get_tree_sitter_parser(lang)
                            ts_parser = parser_cache[lang]
                        if ts_parser is not None:
                            self._used_tree_sitter = True
                            entries[rel_posix] = _parse_with_tree_sitter(
                                rel_posix, lang, source, ts_parser
                            )
                        else:
                            entries[rel_posix] = _parse_regex_fallback(rel_posix, lang, source)

        return entries

    @staticmethod
    def _build_dependency_graph(entries: dict[str, FileMapEntry]) -> dict[str, set[str]]:
        """Map file paths to bidirectional import neighbors inside the workspace."""
        # Build lookup from module dotted names & stems to file paths
        module_index: dict[str, list[str]] = {}
        for rel in entries:
            p = PurePosixPath(rel)
            no_ext = p.with_suffix("").as_posix()
            candidates = {no_ext.replace("/", "."), p.stem}
            if no_ext.startswith("src/"):
                stripped = no_ext.removeprefix("src/")
                candidates.add(stripped.replace("/", "."))
                if stripped.endswith("/__init__"):
                    candidates.add(stripped.removesuffix("/__init__").replace("/", "."))
            if no_ext.endswith("/__init__"):
                candidates.add(no_ext.removesuffix("/__init__").replace("/", "."))
            for key in candidates:
                module_index.setdefault(key, []).append(rel)

        graph: dict[str, set[str]] = {rel: set() for rel in entries}
        for rel, entry in entries.items():
            parent_dir = PurePosixPath(rel).parent
            for imp in entry.imports:
                cleaned = imp.strip()
                if not cleaned:
                    continue
                targets: list[str] = []
                if cleaned.startswith("."):
                    # Relative Python or JS/TS import
                    if "/" in cleaned:
                        norm = PurePosixPath(os.path.normpath((parent_dir / cleaned).as_posix())).as_posix()
                        for ext in _EXT_TO_LANG:
                            cand = f"{norm}{ext}"
                            if cand in entries:
                                targets.append(cand)
                    else:
                        mod_tail = cleaned.lstrip(".")
                        if mod_tail:
                            targets.extend(module_index.get(mod_tail, []))
                else:
                    parts = cleaned.split(".")
                    for length in range(len(parts), 0, -1):
                        prefix = ".".join(parts[:length])
                        if prefix in module_index:
                            targets.extend(module_index[prefix])
                            break
                for t in targets:
                    if t != rel and t in graph:
                        graph[rel].add(t)
                        graph[t].add(rel)
        return graph

    @staticmethod
    def _select_hop_neighborhood(
        graph: dict[str, set[str]],
        seeds: list[str],
        max_hops: int,
    ) -> list[str]:
        """BFS out to `max_hops` from seed files, returning ordered paths by proximity."""
        visited: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque()
        for s in seeds:
            norm = _normalize_rel_posix(s)
            if norm in graph and norm not in visited:
                visited[norm] = 0
                queue.append((norm, 0))

        while queue:
            curr, dist = queue.popleft()
            if dist >= max_hops:
                continue
            for nxt in sorted(graph.get(curr, set())):
                if nxt not in visited:
                    visited[nxt] = dist + 1
                    queue.append((nxt, dist + 1))

        return [p for p, _ in sorted(visited.items(), key=lambda kv: (kv[1], kv[0]))]

    def build_for_role(
        self,
        role: str,
        *,
        seed_files: list[str] | None = None,
        must_reuse: list[str] | None = None,
        max_hops: int = 2,
        budget_chars: int | None = None,
    ) -> RepoMapResult:
        """Build a role-scoped, dependency-pruned, budget-bounded Repo Map."""
        entries = self.scan()
        backend = "tree-sitter" if self._used_tree_sitter else "ast+regex"
        if not entries:
            return RepoMapResult(
                backend=backend,
                role=role,
                total_scanned_files=0,
                budget_chars=budget_chars or 12_000,
                content="(Repository currently has no indexed source files.)",
            )

        default_budgets = {
            "architect": 14_000,
            "critic": 14_000,
            "coder": 10_000,
            "tester": 8_000,
            "librarian": 10_000,
        }
        effective_budget = budget_chars or default_budgets.get(role, 12_000)
        graph = self._build_dependency_graph(entries)

        # Combine seed_files + file parts of must_reuse (`path::symbol`)
        seeds: list[str] = []
        for f in seed_files or []:
            seeds.append(_normalize_rel_posix(f))
        for ref in must_reuse or []:
            if "::" in ref:
                seeds.append(_normalize_rel_posix(ref.split("::", 1)[0]))

        if role in ("coder", "tester") and seeds:
            ordered_paths = self._select_hop_neighborhood(graph, seeds, max_hops=max_hops)
            # If seeds are brand-new files not yet on disk, fall back to src/ overview
            if not ordered_paths:
                ordered_paths = sorted(
                    (p for p in entries if p.startswith("src/")),
                    key=lambda p: (-len(graph.get(p, set())), p),
                ) or sorted(entries)
        else:
            # Global coarse Repo Map: prioritize src/ modules with higher connectivity
            ordered_paths = sorted(
                entries.keys(),
                key=lambda p: (
                    0 if p.startswith("src/") else 1,
                    -len(graph.get(p, set())),
                    p,
                ),
            )

        public_only = role in ("architect", "critic", "tester")
        header = (
            f"# Repo Map (role={role}, backend={backend}, "
            f"indexed_files={len(entries)}, budget={effective_budget} chars)"
        )
        blocks: list[str] = [header]
        included: list[str] = []
        used = len(header)

        for rel in ordered_paths:
            entry = entries[rel]
            rendered = self._render_file_entry(entry, public_only=public_only)
            if used + len(rendered) + 2 > effective_budget:
                if not included:
                    cut = max(120, effective_budget - used - 60)
                    blocks.append(rendered[:cut] + "\n... [RepoMap truncated by budget]")
                    included.append(rel)
                else:
                    blocks.append(
                        f"... [{len(ordered_paths) - len(included)} additional file(s) omitted by budget]"
                    )
                break
            blocks.append(rendered)
            included.append(rel)
            used += len(rendered) + 2

        full_text = "\n\n".join(blocks)
        return RepoMapResult(
            backend=backend,
            role=role,
            included_files=included,
            total_scanned_files=len(entries),
            total_chars=len(full_text),
            budget_chars=effective_budget,
            content=full_text,
        )

    @staticmethod
    def _render_file_entry(entry: FileMapEntry, *, public_only: bool) -> str:
        lines: list[str] = [f"{entry.path}:"]
        shown = 0
        for sym in entry.symbols:
            if public_only and not sym.is_public:
                continue
            indent = "    " if sym.parent else "  "
            doc_suffix = f"  # {sym.docstring}" if sym.docstring else ""
            lines.append(f"{indent}{sym.signature}{doc_suffix}")
            shown += 1
        if shown == 0:
            lines.append(f"  ({entry.language}, {entry.line_count} lines, no top-level symbols)")
        return "\n".join(lines)
