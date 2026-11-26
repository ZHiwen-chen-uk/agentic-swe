"""Knowledge layer: ContextRefs verbatim slicing, multi-language Repo Map, and Hot Wiki."""

from agentic_swe.knowledge.context_packer import (
    BaseRAGStore,
    ContextPacker,
    ContextPacket,
    ContextSlice,
    InMemoryRAGStore,
    JsonlRAGStore,
    RAGEntry,
    SymbolExtractor,
    WikiRepository,
    WikiSection,
)
from agentic_swe.knowledge.repo_map import (
    FileMapEntry,
    RepoMapBuilder,
    RepoMapResult,
    SymbolInfo,
)
from agentic_swe.knowledge.wiki_manager import (
    PreferenceProposal,
    WikiFileInfo,
    WikiManager,
    WikiMetadata,
    WikiSectionUpdate,
    WikiSnapshot,
    compute_dependencies_hash,
)

__all__ = [
    "BaseRAGStore",
    "ContextPacker",
    "ContextPacket",
    "ContextSlice",
    "FileMapEntry",
    "InMemoryRAGStore",
    "JsonlRAGStore",
    "PreferenceProposal",
    "RAGEntry",
    "RepoMapBuilder",
    "RepoMapResult",
    "SymbolExtractor",
    "SymbolInfo",
    "WikiFileInfo",
    "WikiManager",
    "WikiMetadata",
    "WikiRepository",
    "WikiSection",
    "WikiSectionUpdate",
    "WikiSnapshot",
    "compute_dependencies_hash",
]
