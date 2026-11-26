"""Lightweight workspace sync & GCE/GCS cloud deployment helpers (Phase 4).

Enforces ARCHITECTURE_v2.md §2.6:
- Heavy runtime artifacts (`runs/`, `logs/`, `worktrees/`, `rag/`) remain strictly local.
- Lightweight sync transfers ONLY `global_wiki/`, `project_wiki/`, and safe config
  templates (`models.yaml`, `.env.example`), strictly blocking `.env` and key material.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field

from agentic_swe.config import AppConfig

_FORBIDDEN_SYNC_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.key",
    "*.pem",
    "secrets",
    "secrets/*",
    "billing_baselines.json",
    "runs/*",
    "logs/*",
    "worktrees/*",
    "rag/*",
)

_GCS_URI_RE = re.compile(r"^gs://[a-z0-9][a-z0-9._-]{1,61}[a-z0-9](?:/[A-Za-z0-9._/-]*)?$")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _is_forbidden_sync_path(logical_posix: str) -> bool:
    norm = PurePosixPath(logical_posix.replace("\\", "/")).as_posix().removeprefix("./")
    parts = norm.split("/")
    fname = parts[-1]
    for pat in _FORBIDDEN_SYNC_PATTERNS:
        if (
            fnmatch.fnmatch(norm, pat)
            or fnmatch.fnmatch(fname, pat)
            or any(fnmatch.fnmatch(seg, pat) for seg in parts)
        ):
            return True
    return False


class SyncFileItem(BaseModel):
    """Single lightweight file eligible for cross-machine or GCS sync."""

    logical_path: str
    local_path: str
    size_bytes: int
    sha256: str


class SyncManifest(BaseModel):
    """Manifest embedded in exported lightweight sync bundles."""

    schema_version: str = "1.0.0"
    exported_at: str = Field(default_factory=_utc_now)
    files: list[SyncFileItem] = Field(default_factory=list)
    total_bytes: int = 0


class SyncImportResult(BaseModel):
    """Summary of restored lightweight files from a sync bundle."""

    restored_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    blocked_files: list[str] = Field(default_factory=list)


class WorkspaceSyncManager:
    """Packs/restores lightweight Wiki & config templates and builds safe GCS rsync commands."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        global_wiki_dir: str | Path,
        project_wiki_dir: str | Path,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.global_wiki_dir = Path(global_wiki_dir).resolve()
        self.project_wiki_dir = Path(project_wiki_dir).resolve()

    @classmethod
    def from_app_config(cls, cfg: AppConfig) -> WorkspaceSyncManager:
        return cls(
            project_root=cfg.paths.project_root,
            global_wiki_dir=cfg.paths.global_wiki_dir,
            project_wiki_dir=cfg.paths.workspace_root / "project_wiki",
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def collect_light_files(self) -> list[SyncFileItem]:
        """Enumerate all allowed lightweight files (global_wiki, project_wiki, config templates)."""
        items: list[SyncFileItem] = []

        def _scan_dir(base: Path, logical_prefix: str) -> None:
            if not base.is_dir():
                return
            for fpath in sorted(base.rglob("*")):
                if not fpath.is_file():
                    continue
                rel = PurePosixPath(fpath.relative_to(base).as_posix()).as_posix()
                logical = f"{logical_prefix}/{rel}"
                if _is_forbidden_sync_path(logical):
                    continue
                items.append(
                    SyncFileItem(
                        logical_path=logical,
                        local_path=str(fpath.resolve()),
                        size_bytes=fpath.stat().st_size,
                        sha256=self._sha256(fpath),
                    )
                )

        _scan_dir(self.global_wiki_dir, "global_wiki")
        _scan_dir(self.project_wiki_dir, "project_wiki")

        for cfg_name in ("models.yaml", ".env.example"):
            cand = self.project_root / cfg_name
            if cand.is_file():
                items.append(
                    SyncFileItem(
                        logical_path=f"config/{cfg_name}",
                        local_path=str(cand.resolve()),
                        size_bytes=cand.stat().st_size,
                        sha256=self._sha256(cand),
                    )
                )

        return items

    def export_bundle(self, output_zip: str | Path) -> SyncManifest:
        """Create a portable, secret-free zip bundle of lightweight knowledge & config templates."""
        out_path = Path(output_zip).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        items = self.collect_light_files()
        manifest = SyncManifest(
            files=items,
            total_bytes=sum(i.size_bytes for i in items),
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in items:
                zf.write(item.local_path, arcname=item.logical_path)
            zf.writestr(
                "sync_manifest.json",
                json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False),
            )
        return manifest

    def import_bundle(
        self, bundle_zip: str | Path, *, overwrite: bool = True
    ) -> SyncImportResult:
        """Safely restore lightweight files from a sync zip bundle (blocking traversal & secrets)."""
        zpath = Path(bundle_zip).resolve()
        if not zpath.is_file():
            raise FileNotFoundError(f"Sync bundle not found: {zpath}")

        restored: list[str] = []
        skipped: list[str] = []
        blocked: list[str] = []

        roots = {
            "global_wiki": self.global_wiki_dir,
            "project_wiki": self.project_wiki_dir,
            "config": self.project_root,
        }

        with zipfile.ZipFile(zpath, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename == "sync_manifest.json":
                    continue
                raw_name = info.filename.replace("\\", "/")
                parts = [p for p in raw_name.split("/") if p not in ("", ".")]
                if not parts or any(p == ".." for p in parts) or raw_name.startswith("/"):
                    blocked.append(raw_name)
                    continue

                prefix = parts[0]
                if prefix not in roots or len(parts) < 2:
                    blocked.append(raw_name)
                    continue

                logical = "/".join(parts)
                if _is_forbidden_sync_path(logical):
                    blocked.append(raw_name)
                    continue

                sub_rel = "/".join(parts[1:])
                if prefix == "config" and sub_rel not in ("models.yaml", ".env.example"):
                    blocked.append(raw_name)
                    continue

                target_root = roots[prefix]
                dest = (target_root / sub_rel).resolve()
                if not dest.is_relative_to(target_root):
                    blocked.append(raw_name)
                    continue

                if dest.exists() and not overwrite:
                    skipped.append(logical)
                    continue

                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info.filename))
                restored.append(logical)

        return SyncImportResult(
            restored_files=sorted(restored),
            skipped_files=sorted(skipped),
            blocked_files=sorted(blocked),
        )

    def build_gcs_sync_commands(
        self,
        bucket_uri: str,
        *,
        direction: Literal["push", "pull"] = "push",
        dry_run: bool = False,
        gcloud_bin: str = "gcloud",
    ) -> list[list[str]]:
        """Build safe `gcloud storage rsync` commands for GCS lightweight sync."""
        cleaned_uri = bucket_uri.strip().rstrip("/")
        if not _GCS_URI_RE.match(cleaned_uri):
            raise ValueError(
                f"Invalid GCS bucket URI '{bucket_uri}'. Expected format: gs://bucket-name/prefix"
            )

        exclude_regex = r"(^|/)(\.env(\..*)?|.*\.key|.*\.pem|billing_baselines\.json|secrets/.*)$"
        pairs = [
            (str(self.global_wiki_dir), f"{cleaned_uri}/global_wiki"),
            (str(self.project_wiki_dir), f"{cleaned_uri}/project_wiki"),
        ]

        commands: list[list[str]] = []
        for local_dir, remote_uri in pairs:
            src, dst = (local_dir, remote_uri) if direction == "push" else (remote_uri, local_dir)
            cmd = [
                gcloud_bin,
                "storage",
                "rsync",
                "--recursive",
                f"--exclude={exclude_regex}",
            ]
            if dry_run:
                cmd.append("--dry-run")
            cmd.extend([src, dst])
            commands.append(cmd)

        # Also sync safe config templates explicitly (never .env)
        for cfg_name in ("models.yaml", ".env.example"):
            local_cfg = str(self.project_root / cfg_name)
            remote_cfg = f"{cleaned_uri}/config/{cfg_name}"
            src, dst = (local_cfg, remote_cfg) if direction == "push" else (remote_cfg, local_cfg)
            cmd = [gcloud_bin, "storage", "cp"]
            if dry_run:
                cmd.append("--dry-run")
            cmd.extend([src, dst])
            commands.append(cmd)

        return commands
