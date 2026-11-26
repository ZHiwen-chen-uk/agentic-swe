"""Cold-experience Vector RAG store with pluggable BaseEmbedder backends (Phase 4).

Implements `BaseRAGStore` so `ContextPacker` and pipelines seamlessly upgrade from
keyword lookup to persistent hybrid vector + lexical retrieval:
- `BaseEmbedder`: unified embedding protocol
- `LocalHashEmbedder`: zero-dependency offline feature-hashing embedder (fast & deterministic)
- `OpenAIEmbedder`: OpenAI / Ollama / vLLM `/v1/embeddings` adapter
- `GeminiEmbedder`: Google Gemini `embedContent` REST adapter
- `VectorRAGStore`: atomic JSONL-backed hybrid cosine + keyword RAG index with codebase chunking
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath

import httpx
from pydantic import BaseModel, Field, ValidationError

from agentic_swe.knowledge.context_packer import BaseRAGStore, RAGEntry
from agentic_swe.tools.schemas import DEFAULT_READ_DENYLIST

logger = logging.getLogger(__name__)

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

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _tokenize_for_embedding(text: str) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Split camelCase and snake_case so `ZeroDivisionError` & `zero_division` align
        parts = _CAMEL_SPLIT_RE.sub(" ", tok).replace("_", " ").lower().split()
        if tok.lower() not in parts:
            tokens.append(tok.lower())
        tokens.extend(p for p in parts if len(p) >= 2)
    return tokens


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [round(x / norm, 6) for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


class BaseEmbedder(ABC):
    """Pluggable embedding backend protocol (local hash, OpenAI/Ollama, Gemini)."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        vecs = self.embed_texts([text])
        return vecs[0] if vecs else [0.0] * self.dimension


class LocalHashEmbedder(BaseEmbedder):
    """Zero-dependency deterministic offline embedder using signed token & char n-gram hashing."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._dim = dimension

    @property
    def name(self) -> str:
        return f"local-hash-{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _tokenize_for_embedding(text)
        if not tokens:
            return vec

        for tok in tokens:
            # Word feature (weight 2.0)
            digest = hashlib.sha256(f"w:{tok}".encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 2.0

            # Character 3-grams for partial/stem resilience (weight 0.6)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    g_dig = hashlib.sha256(f"g:{gram}".encode()).digest()
                    g_idx = int.from_bytes(g_dig[:4], "little") % self._dim
                    g_sign = 1.0 if (g_dig[4] & 1) == 0 else -1.0
                    vec[g_idx] += g_sign * 0.6

        return _l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAIEmbedder(BaseEmbedder):
    """Adapter for OpenAI & OpenAI-compatible `/v1/embeddings` endpoints (Ollama/vLLM)."""

    def __init__(
        self,
        *,
        model_id: str = "text-embedding-3-small",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 1536,
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self._api_key = api_key
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self._dim = dimension
        self.timeout_sec = timeout_sec
        self._client = client

    @property
    def name(self) -> str:
        return f"openai:{self.model_id}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        key = self._api_key or os.environ.get(self.api_key_env, "").strip() or None
        url = f"{self.base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": self.model_id, "input": texts}

        if self._client is not None:
            resp = self._client.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
        else:
            with httpx.Client(timeout=self.timeout_sec) as c:
                resp = c.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors = [_l2_normalize([float(x) for x in item["embedding"]]) for item in ordered]
        if vectors:
            self._dim = len(vectors[0])
        return vectors


class GeminiEmbedder(BaseEmbedder):
    """Adapter for Google Gemini `embedContent` REST API."""

    def __init__(
        self,
        *,
        model_id: str = "text-embedding-004",
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        base_url: str = "https://generativelanguage.googleapis.com",
        dimension: int = 768,
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self._api_key = api_key
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self._dim = dimension
        self.timeout_sec = timeout_sec
        self._client = client

    @property
    def name(self) -> str:
        return f"gemini:{self.model_id}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        key = self._api_key or os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ValueError(f"Missing Gemini API key in env '{self.api_key_env}'.")
        url = f"{self.base_url}/v1beta/models/{self.model_id}:embedContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        vectors: list[list[float]] = []

        def _call(c: httpx.Client) -> None:
            for text in texts:
                payload = {"content": {"parts": [{"text": text}]}}
                resp = c.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                vals = ((resp.json().get("embedding") or {}).get("values")) or []
                vec = _l2_normalize([float(x) for x in vals])
                if vec:
                    self._dim = len(vec)
                vectors.append(vec)

        if self._client is not None:
            _call(self._client)
        else:
            with httpx.Client(timeout=self.timeout_sec) as c:
                _call(c)
        return vectors


class VectorRAGRecord(BaseModel):
    """Persisted JSONL record pairing a RAGEntry with its L2-normalized vector."""

    entry: RAGEntry
    embedding: list[float] = Field(default_factory=list)
    embedder_name: str = ""


class ScoredRAGHit(BaseModel):
    """Ranked search hit exposing hybrid cosine + lexical score breakdown."""

    entry: RAGEntry
    score: float
    cosine_score: float
    keyword_boost: float


def _is_denied(rel_posix: str, denylist: list[str]) -> bool:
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


class VectorRAGStore(BaseRAGStore):
    """Persistent hybrid vector + lexical cold-experience RAG store."""

    def __init__(
        self,
        store_path: str | Path | None = None,
        *,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self.store_path = Path(store_path).resolve() if store_path is not None else None
        self.embedder: BaseEmbedder = embedder or LocalHashEmbedder()
        self._lock = threading.Lock()
        self._records: dict[str, VectorRAGRecord] = {}
        if self.store_path is not None and self.store_path.is_file():
            self._load_from_disk()

    def _entry_text(self, entry: RAGEntry) -> str:
        return "\n".join(
            part for part in (entry.title, entry.content, " ".join(entry.tags)) if part
        )

    def _load_from_disk(self) -> None:
        assert self.store_path is not None
        needs_reembed: list[RAGEntry] = []
        for line in self.store_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict):
                continue
            try:
                if "entry" in raw:
                    rec = VectorRAGRecord.model_validate(raw)
                else:
                    # Seamless upgrade from plain Phase 2/3 JsonlRAGStore format!
                    entry = RAGEntry.model_validate(raw)
                    rec = VectorRAGRecord(entry=entry)
            except ValidationError:
                continue

            if (
                not rec.embedding
                or len(rec.embedding) != self.embedder.dimension
                or (rec.embedder_name and rec.embedder_name != self.embedder.name)
            ):
                needs_reembed.append(rec.entry)
            else:
                self._records[rec.entry.id] = rec

        if needs_reembed:
            vecs = self.embedder.embed_texts([self._entry_text(e) for e in needs_reembed])
            for entry, vec in zip(needs_reembed, vecs, strict=True):
                self._records[entry.id] = VectorRAGRecord(
                    entry=entry, embedding=vec, embedder_name=self.embedder.name
                )

    def _persist_unlocked(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(self._records[k].model_dump(), ensure_ascii=False)
            for k in sorted(self._records)
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        fd, tmp_name = tempfile.mkstemp(
            prefix=".vrag_", suffix=".tmp", dir=str(self.store_path.parent)
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload.encode("utf-8"))
            os.replace(tmp_name, self.store_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def upsert(self, entry: RAGEntry) -> None:
        self.upsert_many([entry])

    def upsert_many(self, entries: list[RAGEntry]) -> int:
        if not entries:
            return 0
        vectors = self.embedder.embed_texts([self._entry_text(e) for e in entries])
        with self._lock:
            for entry, vec in zip(entries, vectors, strict=True):
                self._records[entry.id] = VectorRAGRecord(
                    entry=entry, embedding=vec, embedder_name=self.embedder.name
                )
            self._persist_unlocked()
        return len(entries)

    def delete(self, rag_id: str) -> bool:
        with self._lock:
            if rag_id not in self._records:
                return False
            del self._records[rag_id]
            self._persist_unlocked()
            return True

    def get_by_id(self, rag_id: str) -> RAGEntry | None:
        with self._lock:
            rec = self._records.get(rag_id)
            return rec.entry if rec is not None else None

    def search_with_scores(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_score: float = 0.05,
        tags: list[str] | None = None,
    ) -> list[ScoredRAGHit]:
        """Hybrid search combining L2 cosine similarity and normalized token overlap."""
        cleaned = query.strip()
        if not cleaned or top_k <= 0:
            return []

        q_vec = self.embedder.embed_query(cleaned)
        q_tokens = set(_tokenize_for_embedding(cleaned))
        req_tags = {t.lower() for t in (tags or [])}

        with self._lock:
            records = list(self._records.values())

        hits: list[ScoredRAGHit] = []
        for rec in records:
            if req_tags and not (req_tags & {t.lower() for t in rec.entry.tags}):
                continue
            cos = max(0.0, cosine_similarity(q_vec, rec.embedding))
            e_tokens = set(_tokenize_for_embedding(self._entry_text(rec.entry)))
            overlap = (len(q_tokens & e_tokens) / len(q_tokens)) if q_tokens else 0.0
            score = round(0.78 * cos + 0.22 * overlap, 6)
            if score >= min_score:
                hits.append(
                    ScoredRAGHit(
                        entry=rec.entry,
                        score=score,
                        cosine_score=round(cos, 6),
                        keyword_boost=round(overlap, 6),
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.entry.id))
        return hits[:top_k]

    def search(self, query: str, *, top_k: int = 3) -> list[RAGEntry]:
        """BaseRAGStore interface method used directly by ContextPacker."""
        return [hit.entry for hit in self.search_with_scores(query, top_k=top_k)]

    def index_workspace_files(
        self,
        workspace_root: str | Path,
        *,
        commit_sha: str | None = None,
        chunk_lines: int = 80,
        overlap_lines: int = 10,
        extensions: tuple[str, ...] = (".py", ".ts", ".tsx", ".js", ".go", ".rs", ".md"),
    ) -> int:
        """Chunk and index a large repository into cold Vector RAG (respecting read_denylist)."""
        ws = Path(workspace_root).resolve()
        entries: list[RAGEntry] = []

        for dirpath, dirnames, filenames in os.walk(ws):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                if not fname.lower().endswith(extensions):
                    continue
                fpath = (Path(dirpath) / fname).resolve()
                if not fpath.is_relative_to(ws):
                    continue
                rel = PurePosixPath(fpath.relative_to(ws).as_posix()).as_posix()
                if _is_denied(rel, DEFAULT_READ_DENYLIST):
                    continue
                try:
                    raw = fpath.read_bytes()
                    if len(raw) > 512_000 or b"\x00" in raw[:4096]:
                        continue
                    lines = raw.decode("utf-8", errors="replace").splitlines()
                except OSError:
                    continue

                step = max(1, chunk_lines - overlap_lines)
                for start in range(0, max(1, len(lines)), step):
                    end = min(len(lines), start + chunk_lines)
                    snippet = "\n".join(lines[start:end]).strip()
                    if not snippet:
                        continue
                    chunk_id = f"code:{rel}:{start + 1}-{end}"
                    entries.append(
                        RAGEntry(
                            id=chunk_id,
                            title=f"{rel} (lines {start + 1}-{end})",
                            content=snippet,
                            tags=["codebase", Path(fname).suffix.lstrip(".")],
                            source=rel,
                            commit_sha=commit_sha,
                        )
                    )
                    if end >= len(lines):
                        break

        return self.upsert_many(entries)
