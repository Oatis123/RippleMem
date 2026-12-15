"""ChromaDB vector memory store with pluggable Embedder support."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import chromadb

from .embeddings import Embedder

logger = logging.getLogger("ripplemem.vector")


def _build_collection_name(base_name: str, collection_key: str) -> str:
    """Create a valid ChromaDB collection name (3..63 chars, [a-zA-Z0-9._-])."""
    raw = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{base_name}_{collection_key}").strip("._-")
    if len(raw) < 3:
        raw = f"rm_{raw}".ljust(3, "0")
    if len(raw) > 63:
        raw = raw[:63].rstrip("._-")
    return raw


class VectorMemory:
    """Persistent ChromaDB store using cosine similarity and an injected Embedder."""

    def __init__(
        self,
        embedder: Embedder,
        db_path: str | Path,
        *,
        collection_name: str = "ripplemem",
        query_k: int = 5,
        threshold: float = 0.6,
    ) -> None:
        self.embedder = embedder
        self.db_path = Path(db_path)
        self.query_k = query_k
        self.threshold = threshold

        self.db_path.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=str(self.db_path))

        safe_name = _build_collection_name(collection_name, embedder.collection_key)
        self.collection = self.chroma_client.get_or_create_collection(
            name=safe_name,
            metadata={"hnsw:space": "cosine"},
        )

    def find_closest(
        self,
        text: str,
        *,
        is_query: bool = False,
        embedding: list[float] | None = None,
    ) -> tuple[str, str, float] | None:
        """Return ``(node_id, document, cosine_similarity)`` for the closest match, or ``None``."""
        if self.collection.count() == 0:
            return None

        vector = embedding
        if vector is None:
            vector = (
                self.embedder.embed_query(text)
                if is_query
                else self.embedder.embed_passage(text)
            )

        result = self.collection.query(
            query_embeddings=[vector],
            n_results=1,
            include=["distances", "documents"],
        )
        ids = result.get("ids") or []
        distances = result.get("distances") or []
        documents = result.get("documents") or []
        if not ids or not ids[0]:
            return None

        similarity = 1.0 - float(distances[0][0])
        return ids[0][0], documents[0][0], similarity

    def remember(
        self,
        node_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        *,
        threshold: float | None = None,
        embedding: list[float] | None = None,
    ) -> list[tuple[str, float]]:
        """Store a memory embedding and return semantically similar existing node IDs."""
        eff_threshold = threshold if threshold is not None else self.threshold
        vector = embedding if embedding is not None else self.embedder.embed_passage(text)

        similarities: list[tuple[str, float]] = []
        existing_count = self.collection.count()
        if existing_count > 0:
            result = self.collection.query(
                query_embeddings=[vector],
                n_results=min(self.query_k, existing_count),
                include=["distances"],
            )
            if result and result.get("distances") and result["distances"][0]:
                for res_id, dist in zip(result["ids"][0], result["distances"][0], strict=True):
                    sim = 1.0 - float(dist)
                    if sim >= eff_threshold:
                        similarities.append((res_id, sim))

        meta = dict(metadata) if metadata else {}
        meta.setdefault("created_at", str(time.time()))

        self.collection.add(
            ids=[node_id],
            embeddings=[vector],
            documents=[text],
            metadatas=[meta],
        )
        return similarities

    def recall(self, query: str) -> tuple[str, str] | None:
        """Return ``(node_id, text)`` of the top semantic match for ``query``, or ``None``."""
        closest = self.find_closest(query, is_query=True)
        if closest is None:
            return None
        node_id, document, _ = closest
        return node_id, document

    def delete(self, node_id: str) -> bool:
        try:
            self.collection.delete(ids=[node_id])
            return True
        except Exception as exc:
            logger.error("Vector delete error for %s: %s", node_id, exc)
            return False

    def update(self, node_id: str, new_text: str, metadata: dict[str, Any] | None = None) -> bool:
        try:
            meta = dict(metadata) if metadata else {}
            meta.setdefault("created_at", str(time.time()))
            vector = self.embedder.embed_passage(new_text)
            self.collection.update(
                ids=[node_id],
                embeddings=[vector],
                documents=[new_text],
                metadatas=[meta],
            )
            return True
        except Exception as exc:
            logger.error("Vector update error for %s: %s", node_id, exc)
            return False
