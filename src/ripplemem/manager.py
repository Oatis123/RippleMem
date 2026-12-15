"""RippleMem orchestrator unifying vector, lexical (FTS5), and weighted graph memory."""

from __future__ import annotations

import logging
import random
import threading
import uuid
from datetime import datetime
from types import TracebackType
from typing import Any

from .config import RippleMemConfig
from .embeddings import Embedder, create_embedder
from .graph import Graph, Node
from .lexical import LexicalMemory
from .vector import VectorMemory

logger = logging.getLogger("ripplemem.manager")


class RippleMem:
    """Hybrid associative memory manager for AI agents.

    Combines three synchronized stores:
    1. Vector memory (ChromaDB) for semantic entry points and edge weighting.
    2. Lexical memory (SQLite FTS5 + Dice) for exact keyword/entity links.
    3. Weighted associative graph (JSON) for 1-hop and 2-hop "ripple" recall.
    """

    def __init__(
        self,
        config: RippleMemConfig | None = None,
        *,
        embedder: Embedder | None = None,
        **config_kwargs: Any,
    ) -> None:
        if config is not None and config_kwargs:
            raise ValueError("Pass either 'config' or keyword config arguments, not both.")

        self.config = config if config is not None else RippleMemConfig(**config_kwargs)
        self.embedder: Embedder = embedder if embedder is not None else create_embedder(self.config)

        assert self.config.vector_db_path is not None
        assert self.config.lexical_db_path is not None
        assert self.config.graph_path is not None

        self.v_memory = VectorMemory(
            embedder=self.embedder,
            db_path=self.config.vector_db_path,
            collection_name=self.config.collection_name,
            query_k=self.config.vector_query_k,
            threshold=self.config.vector_threshold,
        )
        self.l_memory = LexicalMemory(
            db_path=self.config.lexical_db_path,
            threshold=self.config.lexical_threshold,
            default_limit=self.config.lexical_limit,
            stop_words=self.config.stop_words,
        )
        self.graph = Graph(nodes_file_path=self.config.graph_path)
        self._write_lock = threading.RLock()
        logger.info("RippleMem initialized at %s", self.config.data_dir)

    def _link_node(
        self,
        node_id: str,
        v_relevant: list[tuple[str, float]],
        l_relevant: list[tuple[str, float]],
    ) -> None:
        for other_id, sim in v_relevant:
            if other_id == node_id:
                continue
            if sim <= self.config.edge_level2_threshold:
                level = 1
            elif sim <= self.config.edge_level3_threshold:
                level = 2
            else:
                level = 3
            self.graph.add_edge(from_id=node_id, to_id=other_id, level=level)

        for other_id, _ in l_relevant:
            if other_id == node_id:
                continue
            self.graph.add_edge(from_id=node_id, to_id=other_id, level=2)

    def remember(
        self,
        text: str,
        type: str = "fact",
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Save a new memory across all three stores and wire associative edges.

        Returns the saved ``node_id`` (or the existing ``node_id`` if deduplicated),
        or ``None`` on error.
        """
        cleaned = text.strip()
        if not cleaned:
            logger.warning("[REMEMBER] Skipped empty text.")
            return None

        with self._write_lock:
            try:
                embedding = self.embedder.embed_passage(cleaned)

                if type == "fact":
                    closest = self.v_memory.find_closest(cleaned, embedding=embedding)
                    if closest is not None:
                        existing_id, _, best_sim = closest
                        if best_sim > self.config.dedup_threshold:
                            logger.debug(
                                "[REMEMBER] Fact skipped due to high similarity (%.3f): %s",
                                best_sim,
                                cleaned,
                            )
                            return existing_id

                node_id = str(uuid.uuid4())
                meta = dict(metadata) if metadata else {}
                meta.setdefault("type", type)

                v_relevant = self.v_memory.remember(
                    node_id=node_id,
                    text=cleaned,
                    metadata=meta,
                    embedding=embedding,
                )
                l_relevant = self.l_memory.remember(
                    node_id=node_id,
                    text=cleaned,
                    metadata=meta,
                )

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.graph.add_node(Node(data=cleaned, type=type, timestamp=timestamp), id=node_id)
                self._link_node(node_id, v_relevant, l_relevant)
                self.graph.save_nodes()

                logger.info("[REMEMBER] Saved (%s) [%s]: %s", type, node_id[:8], cleaned)
                return node_id
            except Exception as exc:
                logger.error("[REMEMBER Error]: %s", exc)
                return None

    def recall(self, query: str, top_k: int = 10) -> list[str]:
        """Find the closest semantic anchor and ripple out to associated graph neighbours."""
        try:
            search_result = self.v_memory.recall(query=query)
            if not search_result:
                logger.info("[RECALL] Query: %r | Retrieved 0 memories", query)
                return []

            memory_id, text = search_result
            with self._write_lock:
                neighbours = self.graph.find_neighbours(node_id=memory_id, count=top_k)

            recalled = [text] + neighbours
            logger.info("[RECALL] Query: %r | Retrieved %d memories", query, len(recalled))
            return recalled
        except Exception as exc:
            logger.error("[RECALL Error]: %s", exc)
            return []

    def target_recall(self, queries: list[str]) -> dict[str, tuple[str, str]]:
        """Return the top ``(memory_id, text)`` semantic match for each query string."""
        try:
            results: dict[str, tuple[str, str]] = {}
            for query in queries:
                match = self.v_memory.recall(query=query)
                if match is not None:
                    results[query] = match
            logger.info("[TARGET RECALL] Matched %d/%d queries", len(results), len(queries))
            return results
        except Exception as exc:
            logger.error("[TARGET RECALL Error]: %s", exc)
            return {}

    def random_memory(self, type: str = "fact") -> dict[str, Any] | None:
        """Pick a random memory node of the given type."""
        with self._write_lock:
            candidates = [
                (node_id, node)
                for node_id, node in self.graph.nodes.items()
                if node.type == type
            ]
        if not candidates:
            return None
        memory_id, node = random.choice(candidates)
        return {
            "id": memory_id,
            "text": node.data,
            "type": node.type,
            "timestamp": node.timestamp,
        }

    def graph_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Return a snapshot of all nodes and deduplicated undirected links."""
        with self._write_lock:
            return self.graph.snapshot()

    def delete(self, memory_id: str) -> bool:
        """Delete a memory from ChromaDB, SQLite FTS5, and the associative graph."""
        with self._write_lock:
            try:
                v_ok = self.v_memory.delete(memory_id)
                l_ok = self.l_memory.delete(memory_id)
                g_ok = self.graph.delete(memory_id)
                logger.info("[DELETE] Memory %s deleted.", memory_id)
                return v_ok and l_ok and g_ok
            except Exception as exc:
                logger.error("[DELETE Error]: %s", exc)
                return False

    def update(
        self,
        memory_id: str,
        new_text: str,
        type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Replace a memory's text and rebuild its vector, lexical, and graph links."""
        cleaned = (new_text or "").strip()
        if not cleaned:
            logger.warning("[UPDATE] Skipped for %s: empty new text, old memory kept.", memory_id)
            return False

        with self._write_lock:
            try:
                # Compute embedding BEFORE deleting so API failures never destroy existing data.
                embedding = self.embedder.embed_passage(cleaned)
                existing_node = self.graph.get_node(memory_id)
                resolved_type = type or (existing_node.type if existing_node else "fact")

                self.delete(memory_id)

                meta = dict(metadata) if metadata else {}
                meta.setdefault("type", resolved_type)

                v_relevant = self.v_memory.remember(
                    node_id=memory_id,
                    text=cleaned,
                    metadata=meta,
                    embedding=embedding,
                )
                l_relevant = self.l_memory.remember(
                    node_id=memory_id,
                    text=cleaned,
                    metadata=meta,
                )

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.graph.add_node(
                    Node(data=cleaned, type=resolved_type, timestamp=timestamp),
                    id=memory_id,
                )
                self._link_node(memory_id, v_relevant, l_relevant)
                self.graph.save_nodes()

                logger.info("[UPDATE] Memory %s updated: %s", memory_id, cleaned)
                return True
            except Exception as exc:
                logger.error("[UPDATE Error]: %s", exc)
                return False

    def close(self) -> None:
        """Close underlying database connections."""
        self.l_memory.close()

    def __enter__(self) -> RippleMem:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
