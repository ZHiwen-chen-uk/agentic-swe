"""Deterministic DAG hard validation (Decision Defense Line #1).

Checks performed without invoking any LLM:
1. Non-empty DAG and unique valid node IDs.
2. Reference integrity of `depends_on` (rejecting missing IDs and self-dependencies).
3. Kahn topological sort with exact cycle reporting.
4. Path boundary & role separation (`target_files` are product code under the source roots,
   `test_files` are test files (see `tools/layout.py`), no path traversal or read-denylist hits).
5. File existence verification for `must_reuse` (`path::symbol`) and `context_refs.file_slices`
   (must exist on disk OR be produced by an ancestor dependency node).
6. Dependency conflict detection: unordered sibling nodes may not own overlapping files.
"""

from __future__ import annotations

import fnmatch
from collections import deque
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.core.state import TaskNode
from agentic_swe.mcp.protocol import parse_mcp_resource_ref
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import DEFAULT_READ_DENYLIST, is_test_infrastructure


class DAGValidationResult(BaseModel):
    """Outcome of deterministic ArchitectPlan validation."""

    valid: bool
    execution_order: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _module_ref_to_path(ref: str, ws: Path) -> str:
    """`pkg.mod::Name` -> `pkg/mod.py::Name` when that module exists on disk; else unchanged."""
    if "::" not in ref:
        return ref
    raw_path, symbol = ref.split("::", 1)
    module = raw_path.strip()
    if not module or "/" in module or "\\" in module or module.endswith(".py"):
        return ref
    parts = module.split(".")
    if not all(part.isidentifier() for part in parts):
        return ref
    for rel in ("/".join(parts) + ".py", "/".join(parts) + "/__init__.py"):
        for prefix in ("", "src/", "lib/"):
            if (ws / (prefix + rel)).is_file():
                return f"{prefix}{rel}::{symbol}"
    return ref


def _normalize_path(raw: str) -> tuple[str | None, str | None]:
    """Validate and normalize a workspace-relative POSIX path."""
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned:
        return None, "Empty or NUL-containing path."
    if cleaned.startswith(("/", "\\")) or (len(cleaned) >= 2 and cleaned[1] == ":"):
        return None, f"Absolute path is forbidden: '{raw}'."

    posix = cleaned.replace("\\", "/")
    parts = [p for p in posix.split("/") if p not in ("", ".")]
    if not parts:
        return None, f"Path resolves to workspace root: '{raw}'."
    if any(p == ".." for p in parts):
        return None, f"Path traversal ('..') is forbidden: '{raw}'."

    norm = PurePosixPath(*parts).as_posix()
    if norm == ".git" or norm.startswith(".git/"):
        return None, f"Direct '.git' reference is forbidden: '{raw}'."

    filename = parts[-1]
    for pattern in DEFAULT_READ_DENYLIST:
        pat = pattern.strip().replace("\\", "/").removeprefix("./")
        if not pat:
            continue
        if (
            fnmatch.fnmatch(norm, pat)
            or fnmatch.fnmatch(filename, pat)
            or norm == pat
            or norm.startswith(pat.rstrip("/") + "/")
            or any(fnmatch.fnmatch(seg, pat) for seg in parts)
        ):
            return None, f"Protected path '{norm}' matches denylist pattern '{pat}'."
    return norm, None


def validate_task_dag(
    plan: ArchitectPlan,
    *,
    workspace_root: Path | None = None,
    existing_completed_nodes: dict[str, TaskNode] | None = None,
    known_mcp_servers: set[str] | None = None,
) -> DAGValidationResult:
    """Deterministically validate an ArchitectPlan and compute topological execution order."""
    errors: list[str] = []
    warnings: list[str] = []

    if not plan.nodes:
        return DAGValidationResult(valid=False, errors=["Plan contains zero task nodes."])

    completed_map = existing_completed_nodes or {}
    layout = ProjectLayout.detect(workspace_root) if workspace_root is not None else ProjectLayout()
    src_hint = ", ".join(f"'{r}/'" for r in layout.source_roots)
    test_hint = ", ".join(f"'{r}/'" for r in layout.test_roots) + (
        " or a package `tests/` directory" if layout.inline_tests else ""
    )
    nodes_by_id: dict[str, TaskNodeSpec] = {}
    declaration_index: dict[str, int] = {}

    # 1. Duplicate ID check
    for idx, spec in enumerate(plan.nodes):
        nid = spec.id.strip()
        if not nid:
            errors.append(f"Node at index {idx} has an empty id.")
            continue
        if nid in nodes_by_id:
            errors.append(f"Duplicate node id '{nid}'.")
            continue
        nodes_by_id[nid] = spec
        declaration_index[nid] = idx

    # 2. Dependency integrity & adjacency construction (over active plan nodes)
    in_degree: dict[str, int] = {nid: 0 for nid in nodes_by_id}
    dependents: dict[str, list[str]] = {nid: [] for nid in nodes_by_id}

    for nid, spec in nodes_by_id.items():
        for dep in spec.depends_on:
            if dep == nid:
                errors.append(f"Node '{nid}' cannot depend on itself.")
                continue
            if dep in nodes_by_id:
                dependents[dep].append(nid)
                in_degree[nid] += 1
            elif dep in completed_map:
                # Valid dependency on an already completed upstream node during replan
                continue
            else:
                errors.append(f"Node '{nid}' depends on unknown node '{dep}'.")

    # 3. Kahn topological sort for cycle detection (deterministic declaration tie-breaking)
    ready: deque[str] = deque(
        sorted(
            (nid for nid, deg in in_degree.items() if deg == 0),
            key=lambda x: declaration_index[x],
        )
    )
    topo_order: list[str] = []
    while ready:
        curr = ready.popleft()
        topo_order.append(curr)
        newly_ready: list[str] = []
        for nxt in dependents[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                newly_ready.append(nxt)
        if newly_ready:
            for item in sorted(newly_ready, key=lambda x: declaration_index[x]):
                ready.append(item)

    if len(topo_order) != len(nodes_by_id):
        cycled = sorted(set(nodes_by_id) - set(topo_order))
        errors.append(f"Cycle detected in task DAG involving nodes: {cycled}.")

    # Compute transitive ancestors for valid acyclic portions
    ancestors: dict[str, set[str]] = {nid: set() for nid in nodes_by_id}
    for nid in topo_order:
        for dep in nodes_by_id[nid].depends_on:
            if dep in nodes_by_id:
                ancestors[nid].add(dep)
                ancestors[nid].update(ancestors[dep])
            elif dep in completed_map:
                ancestors[nid].add(dep)

    # 4. Path safety, role separation, and normalized file ownership maps
    norm_targets: dict[str, list[str]] = {}
    norm_tests: dict[str, list[str]] = {}

    for nid, spec in nodes_by_id.items():
        if not spec.target_files:
            errors.append(f"Node '{nid}' must declare at least one file in `target_files`.")

        t_files: list[str] = []
        for raw_f in spec.target_files:
            norm, err = _normalize_path(raw_f)
            if err or norm is None:
                errors.append(f"Node '{nid}' invalid target_file '{raw_f}': {err}")
                continue
            if not layout.is_source(norm):
                errors.append(
                    f"Node '{nid}' target_file '{norm}' violates Coder write boundary "
                    f"(must be product code under {src_hint}, not a test file)."
                )
                continue
            t_files.append(norm)
        norm_targets[nid] = t_files

        ts_files: list[str] = []
        for raw_tf in spec.test_files:
            norm, err = _normalize_path(raw_tf)
            if err or norm is None:
                errors.append(f"Node '{nid}' invalid test_file '{raw_tf}': {err}")
                continue
            if not layout.is_test(norm):
                errors.append(
                    f"Node '{nid}' test_file '{norm}' violates Tester write boundary "
                    f"(must be a test file under {test_hint})."
                )
                continue
            if is_test_infrastructure(norm):
                errors.append(
                    f"Node '{nid}' cannot assign protected test infrastructure '{norm}' to Tester."
                )
                continue
            ts_files.append(norm)
        norm_tests[nid] = ts_files

        for contract in spec.interface_contracts:
            norm_c, err_c = _normalize_path(contract.file_path)
            if err_c or norm_c is None:
                errors.append(
                    f"Node '{nid}' contract '{contract.name}' has invalid file_path "
                    f"'{contract.file_path}': {err_c}"
                )

        for raw_mcp_ref in spec.context_refs.mcp_resources:
            parsed_mcp = parse_mcp_resource_ref(raw_mcp_ref)
            if parsed_mcp is None:
                errors.append(
                    f"Node '{nid}' invalid context_refs.mcp_resources entry '{raw_mcp_ref}': "
                    "expected format '<server_alias>::<resource_uri>'."
                )
                continue
            srv_alias, _res_uri = parsed_mcp
            if known_mcp_servers is not None and srv_alias not in known_mcp_servers:
                errors.append(
                    f"Node '{nid}' context_refs.mcp_resources references unknown or disabled "
                    f"MCP server '{srv_alias}'. Available: {sorted(known_mcp_servers)}."
                )

    # 5. File existence verification (relative to workspace + ancestor outputs)
    ws = workspace_root.resolve() if workspace_root is not None else None
    if ws is not None:
        for nid, spec in nodes_by_id.items():
            upstream_files: set[str] = set()
            for anc_id in ancestors.get(nid, set()):
                if anc_id in norm_targets:
                    upstream_files.update(norm_targets[anc_id])
                    upstream_files.update(norm_tests[anc_id])
                elif anc_id in completed_map:
                    upstream_files.update(completed_map[anc_id].target_files)
                    upstream_files.update(completed_map[anc_id].test_files)

            for fslice in spec.context_refs.file_slices:
                norm_s, err_s = _normalize_path(fslice.path)
                if err_s or norm_s is None:
                    errors.append(
                        f"Node '{nid}' invalid context file_slice '{fslice.path}': {err_s}"
                    )
                    continue
                if norm_s not in upstream_files and not (ws / norm_s).is_file():
                    errors.append(
                        f"Node '{nid}' context_refs.file_slices references missing file '{norm_s}' "
                        "(not on disk and not produced by any upstream dependency)."
                    )

            # Models often write module paths (`pkg.mod::Name`): resolve them to files in place.
            spec.must_reuse = [_module_ref_to_path(r, ws) for r in spec.must_reuse]
            spec.context_refs.reuse_symbols = [
                _module_ref_to_path(r, ws) for r in spec.context_refs.reuse_symbols
            ]
            for sym_ref in [*spec.must_reuse, *spec.context_refs.reuse_symbols]:
                if "::" not in sym_ref:
                    continue
                raw_path, _ = sym_ref.split("::", 1)
                norm_p, err_p = _normalize_path(raw_path)
                if err_p or norm_p is None:
                    errors.append(f"Node '{nid}' invalid reuse_symbol path '{sym_ref}': {err_p}")
                    continue
                if norm_p not in upstream_files and not (ws / norm_p).is_file():
                    errors.append(
                        f"Node '{nid}' references missing reuse file '{norm_p}' in '{sym_ref}' "
                        "(not on disk and not produced by any upstream dependency). "
                        "Use a repository file path: 'path/to/file.py::Symbol'."
                    )

    # 6. Dependency conflict detection: independent nodes must not overlap target_files or test_files
    if len(topo_order) == len(nodes_by_id):
        ids = list(topo_order)
        for i, u in enumerate(ids):
            for v in ids[i + 1 :]:
                ordered = (u in ancestors[v]) or (v in ancestors[u])
                if ordered:
                    continue
                target_overlap = sorted(set(norm_targets[u]) & set(norm_targets[v]))
                if target_overlap:
                    errors.append(
                        f"Dependency conflict: independent nodes '{u}' and '{v}' share "
                        f"target_files {target_overlap}. Add a dependency edge or split ownership."
                    )
                test_overlap = sorted(set(norm_tests[u]) & set(norm_tests[v]))
                if test_overlap:
                    errors.append(
                        f"Dependency conflict: independent nodes '{u}' and '{v}' share "
                        f"test_files {test_overlap}. Add a dependency edge or split ownership."
                    )

    return DAGValidationResult(
        valid=(len(errors) == 0),
        execution_order=topo_order if not errors else [],
        errors=errors,
        warnings=warnings,
    )
