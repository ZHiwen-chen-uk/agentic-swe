"""Hot Wiki manager with commit_sha staleness tracking and human-gated user preferences.

Enforces ARCHITECTURE_v2.md §2.3:
- Project Wiki files carry YAML frontmatter (`commit_sha`, `dependencies_hash`, `updated_at`)
  so outdated knowledge can be detected and evicted.
- Global personal preferences (`user_preferences.md`) can NEVER be mutated directly by an
  agent; Librarian submits `PreferenceProposal` records requiring explicit human approval.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

_FRONTMATTER_RE = re.compile(r"^---\s*\n([\s\S]*?)\n---\s*\n?", re.MULTILINE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wiki_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content.encode("utf-8"))
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _sanitize_wiki_filename(file_name: str) -> str:
    cleaned = file_name.strip().replace("\\", "/")
    if not cleaned or "/" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid wiki file name (must be a flat basename): '{file_name}'")
    if not cleaned.lower().endswith(".md"):
        cleaned += ".md"
    if not re.match(r"^[A-Za-z0-9_.-]+$", cleaned):
        raise ValueError(f"Wiki file name contains unsafe characters: '{file_name}'")
    return cleaned


def compute_dependencies_hash(workspace_root: Path) -> str:
    """Hash dependency manifests (pyproject.toml, package.json, requirements.txt) for staleness."""
    hasher = hashlib.sha256()
    found = False
    for name in ("pyproject.toml", "requirements.txt", "package.json", "go.mod", "Cargo.toml"):
        cand = workspace_root / name
        if cand.is_file():
            found = True
            hasher.update(name.encode("utf-8"))
            hasher.update(cand.read_bytes())
    return hasher.hexdigest()[:12] if found else ""


class WikiMetadata(BaseModel):
    """YAML frontmatter attached to every Librarian-managed project Wiki document."""

    commit_sha: str | None = None
    dependencies_hash: str = ""
    updated_at: str = Field(default_factory=_utc_now)
    source_nodes: list[str] = Field(default_factory=list)
    version: int = 1


class WikiSectionUpdate(BaseModel):
    """Structured section-level update produced by LibrarianAgent."""

    file_name: str = Field(..., min_length=1)
    heading: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    mode: Literal["upsert", "append"] = "upsert"


class PreferenceProposal(BaseModel):
    """Pending change to global user_preferences.md awaiting explicit human confirmation."""

    proposal_id: str = Field(default_factory=lambda: f"pref_{uuid.uuid4().hex[:10]}")
    category: str = "general"
    rule: str = Field(..., min_length=1)
    evidence: str = ""
    source_run_id: str = ""
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: str = Field(default_factory=_utc_now)
    decided_at: str | None = None
    decided_by: str | None = None


class WikiFileInfo(BaseModel):
    """Status summary of a project Wiki file including commit/dependency staleness."""

    file_name: str
    path: str
    commit_sha: str | None = None
    dependencies_hash: str = ""
    updated_at: str | None = None
    is_stale: bool = False
    stale_reason: str = ""
    headings: list[str] = Field(default_factory=list)


class WikiSnapshot(BaseModel):
    """Read-only snapshot exposed to the dashboard Knowledge & Memory tab."""

    project_wiki_dir: str
    global_wiki_dir: str
    current_commit_sha: str | None = None
    files: list[WikiFileInfo] = Field(default_factory=list)
    user_preferences: str = ""
    pending_proposals: list[PreferenceProposal] = Field(default_factory=list)


class WikiManager:
    """Manages project Wiki updates with frontmatter metadata and human-gated preferences."""

    def __init__(
        self,
        *,
        project_wiki_dir: str | Path,
        global_wiki_dir: str | Path,
    ) -> None:
        self.project_wiki_dir = Path(project_wiki_dir).resolve()
        self.global_wiki_dir = Path(global_wiki_dir).resolve()
        self._lock = threading.Lock()

    @property
    def preferences_path(self) -> Path:
        return self.global_wiki_dir / "user_preferences.md"

    @property
    def proposals_path(self) -> Path:
        return self.global_wiki_dir / "preference_proposals.json"

    @staticmethod
    def _split_frontmatter(raw: str) -> tuple[WikiMetadata, str]:
        m = _FRONTMATTER_RE.match(raw)
        if not m:
            return WikiMetadata(), raw
        try:
            parsed = yaml.safe_load(m.group(1)) or {}
            meta = (
                WikiMetadata.model_validate(parsed) if isinstance(parsed, dict) else WikiMetadata()
            )
        except (yaml.YAMLError, ValidationError):
            meta = WikiMetadata()
        body = raw[m.end() :]
        return meta, body

    @staticmethod
    def _render_with_frontmatter(meta: WikiMetadata, body: str) -> str:
        fm = yaml.safe_dump(meta.model_dump(), sort_keys=False, allow_unicode=True).strip()
        cleaned_body = body.lstrip("\n")
        return f"---\n{fm}\n---\n\n{cleaned_body.rstrip()}\n"

    @staticmethod
    def _upsert_section(
        body: str, heading: str, new_content: str, mode: Literal["upsert", "append"]
    ) -> str:
        lines = body.splitlines()
        target_low = heading.strip().lower()
        start_idx: int | None = None
        end_idx: int = len(lines)
        heading_level = 2

        for idx, line in enumerate(lines):
            m = _HEADING_RE.match(line)
            if not m:
                continue
            level = len(m.group(1))
            title = m.group(2).strip()
            if start_idx is None:
                if title.lower() == target_low:
                    start_idx = idx
                    heading_level = level
            elif level <= heading_level:
                end_idx = idx
                break

        section_block = f"{'#' * heading_level} {heading.strip()}\n\n{new_content.strip()}"

        if start_idx is None:
            prefix = body.rstrip()
            if not prefix:
                return section_block + "\n"
            return prefix + "\n\n" + section_block + "\n"

        if mode == "append":
            existing_slice = "\n".join(lines[start_idx:end_idx]).rstrip()
            replacement = existing_slice + "\n\n" + new_content.strip()
        else:
            replacement = section_block

        updated_lines = [*lines[:start_idx], replacement, *lines[end_idx:]]
        return "\n".join(updated_lines).strip() + "\n"

    def apply_updates(
        self,
        updates: list[WikiSectionUpdate],
        *,
        commit_sha: str | None,
        source_nodes: list[str] | None = None,
        dependencies_hash: str = "",
    ) -> list[str]:
        """Atomically upsert/append project Wiki sections stamped with commit_sha metadata."""
        if not updates:
            return []

        updated_files: list[str] = []
        with self._lock:
            self.project_wiki_dir.mkdir(parents=True, exist_ok=True)
            grouped: dict[str, list[WikiSectionUpdate]] = {}
            for upd in updates:
                safe_name = _sanitize_wiki_filename(upd.file_name)
                grouped.setdefault(safe_name, []).append(upd)

            for fname, file_updates in grouped.items():
                fpath = self.project_wiki_dir / fname
                if fpath.is_file():
                    meta, body = self._split_frontmatter(
                        fpath.read_text(encoding="utf-8", errors="replace")
                    )
                    meta.version += 1
                else:
                    meta = WikiMetadata()
                    body = f"# {fpath.stem.replace('_', ' ').title()}\n"

                for upd in file_updates:
                    body = self._upsert_section(body, upd.heading, upd.content, upd.mode)

                meta.commit_sha = commit_sha
                meta.dependencies_hash = dependencies_hash or meta.dependencies_hash
                meta.updated_at = _utc_now()
                merged_nodes = sorted(set(meta.source_nodes) | set(source_nodes or []))
                meta.source_nodes = merged_nodes

                _atomic_write_text(fpath, self._render_with_frontmatter(meta, body))
                updated_files.append(fname)

        return updated_files

    def list_project_wiki_files(
        self,
        *,
        current_commit_sha: str | None = None,
        current_deps_hash: str = "",
    ) -> list[WikiFileInfo]:
        """Inspect project Wiki documents and flag entries stale relative to HEAD / deps."""
        if not self.project_wiki_dir.is_dir():
            return []

        out: list[WikiFileInfo] = []
        for fpath in sorted(self.project_wiki_dir.glob("*.md")):
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            meta, body = self._split_frontmatter(raw)
            headings = [
                m.group(2).strip()
                for ln in body.splitlines()
                if (m := _HEADING_RE.match(ln)) is not None
            ]
            stale_reasons: list[str] = []
            if current_commit_sha and meta.commit_sha and meta.commit_sha != current_commit_sha:
                stale_reasons.append(
                    f"commit drift ({meta.commit_sha[:8]} != {current_commit_sha[:8]})"
                )
            if (
                current_deps_hash
                and meta.dependencies_hash
                and meta.dependencies_hash != current_deps_hash
            ):
                stale_reasons.append("dependency manifest changed")

            out.append(
                WikiFileInfo(
                    file_name=fpath.name,
                    path=str(fpath),
                    commit_sha=meta.commit_sha,
                    dependencies_hash=meta.dependencies_hash,
                    updated_at=meta.updated_at,
                    is_stale=bool(stale_reasons),
                    stale_reason="; ".join(stale_reasons),
                    headings=headings,
                )
            )
        return out

    # === Human-Confirmed Global Personal Preferences ===

    def read_user_preferences(self) -> str:
        if not self.preferences_path.is_file():
            return ""
        return self.preferences_path.read_text(encoding="utf-8", errors="replace")

    def list_preference_proposals(self, *, only_pending: bool = False) -> list[PreferenceProposal]:
        with self._lock:
            proposals = self._load_proposals_unlocked()
        if only_pending:
            return [p for p in proposals if p.status == "pending"]
        return proposals

    def _load_proposals_unlocked(self) -> list[PreferenceProposal]:
        if not self.proposals_path.is_file():
            return []
        try:
            raw = json.loads(self.proposals_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        out: list[PreferenceProposal] = []
        for item in raw:
            try:
                out.append(PreferenceProposal.model_validate(item))
            except ValidationError:
                continue
        return out

    def _save_proposals_unlocked(self, proposals: list[PreferenceProposal]) -> None:
        serialized = json.dumps([p.model_dump() for p in proposals], indent=2, ensure_ascii=False)
        _atomic_write_text(self.proposals_path, serialized)

    def propose_preference(
        self,
        *,
        category: str,
        rule: str,
        evidence: str = "",
        source_run_id: str = "",
    ) -> PreferenceProposal:
        """Queue a global user_preferences.md proposal (never writes preferences directly)."""
        prop = PreferenceProposal(
            category=category.strip() or "general",
            rule=rule.strip(),
            evidence=evidence.strip(),
            source_run_id=source_run_id,
        )
        with self._lock:
            proposals = self._load_proposals_unlocked()
            proposals.append(prop)
            self._save_proposals_unlocked(proposals)
        return prop

    def resolve_preference_proposal(
        self,
        proposal_id: str,
        *,
        approved: bool,
        decided_by: str = "human",
    ) -> PreferenceProposal:
        """Approve or reject a queued preference proposal; writes user_preferences.md ONLY if approved."""
        with self._lock:
            proposals = self._load_proposals_unlocked()
            target: PreferenceProposal | None = None
            for p in proposals:
                if p.proposal_id == proposal_id:
                    target = p
                    break
            if target is None:
                raise KeyError(f"Unknown preference proposal '{proposal_id}'.")
            if target.status != "pending":
                return target

            target.status = "approved" if approved else "rejected"
            target.decided_at = _utc_now()
            target.decided_by = decided_by
            self._save_proposals_unlocked(proposals)

            if approved:
                current = self.read_user_preferences()
                if not current.strip():
                    current = "# User Global Engineering Preferences\n"
                bullet = f"- {target.rule}"
                if target.evidence:
                    bullet += f" *(evidence: {target.evidence})*"
                updated = self._upsert_section(current, target.category, bullet, mode="append")
                _atomic_write_text(self.preferences_path, updated)

            return target

    def snapshot(
        self,
        *,
        current_commit_sha: str | None = None,
        current_deps_hash: str = "",
    ) -> WikiSnapshot:
        return WikiSnapshot(
            project_wiki_dir=str(self.project_wiki_dir),
            global_wiki_dir=str(self.global_wiki_dir),
            current_commit_sha=current_commit_sha,
            files=self.list_project_wiki_files(
                current_commit_sha=current_commit_sha,
                current_deps_hash=current_deps_hash,
            ),
            user_preferences=self.read_user_preferences(),
            pending_proposals=self.list_preference_proposals(only_pending=True),
        )
