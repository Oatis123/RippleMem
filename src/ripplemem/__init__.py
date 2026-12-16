"""RippleMem: hybrid vector, lexical (FTS5), and associative graph memory for AI agents."""

from .config import LLMConfig, RippleMemConfig, UsageCallback
from .embeddings import (
    Embedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    UsageEvent,
    create_embedder,
)
from .extractors import EventExtractor, FactExtractor, ReconciliationResult
from .graph import Graph, Node
from .lexical import DEFAULT_STOP_WORDS, LexicalMemory
from .manager import RippleMem
from .vector import VectorMemory

__version__ = "0.2.1"

__all__ = [
    "DEFAULT_STOP_WORDS",
    "Embedder",
    "EventExtractor",
    "FactExtractor",
    "Graph",
    "LLMConfig",
    "LexicalMemory",
    "Node",
    "OllamaEmbedder",
    "OpenAICompatibleEmbedder",
    "ReconciliationResult",
    "RippleMem",
    "RippleMemConfig",
    "UsageCallback",
    "UsageEvent",
    "VectorMemory",
    "__version__",
    "create_embedder",
]
