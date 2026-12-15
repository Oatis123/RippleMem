"""Integration tests for RippleMem across ChromaDB, SQLite FTS5, and Graph."""

from __future__ import annotations

import threading
from pathlib import Path

from conftest import FakeEmbedder

from ripplemem import RippleMem, RippleMemConfig


def test_remember_recall_dedup_update_and_delete(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    cfg = RippleMemConfig(data_dir=tmp_path, vector_threshold=0.3, lexical_threshold=0.3)
    with RippleMem(config=cfg, embedder=fake_embedder) as mem:
        id1 = mem.remember("Alice prefers Python for backend services", type="fact")
        id2 = mem.remember("Alice uses FastAPI and SQLite for Python backend projects", type="fact")
        assert id1 is not None and id2 is not None and id1 != id2

        # Duplicate fact should return the existing node ID instead of adding a new node.
        dup_id = mem.remember("Alice prefers Python for backend services", type="fact")
        assert dup_id == id1
        assert len(mem.graph) == 2

        # Events are never deduplicated like static facts.
        ev_id = mem.remember("[Python, FastAPI] Discussed backend architecture", type="event")
        assert ev_id is not None
        assert len(mem.graph) == 3

        recalled = mem.recall("Python backend services", top_k=5)
        assert len(recalled) >= 2
        assert "Alice prefers Python for backend services" in recalled

        target = mem.target_recall(["Python backend services"])
        assert "Python backend services" in target
        assert target["Python backend services"][0] == id1

        rand_fact = mem.random_memory("fact")
        assert rand_fact is not None and rand_fact["type"] == "fact"

        # Update preserves type when not specified.
        assert mem.update(id1, "Alice prefers Rust and Python for backend services") is True
        assert mem.graph.find_node(id1) == "Alice prefers Rust and Python for backend services"
        assert mem.graph.get_node(id1).type == "fact"  # type: ignore[union-attr]

        # Empty update is rejected safely.
        assert mem.update(id1, "") is False
        assert mem.graph.find_node(id1) == "Alice prefers Rust and Python for backend services"

        # Delete removes from all three stores.
        assert mem.delete(id1) is True
        assert id1 not in mem.graph.nodes
        assert mem.v_memory.collection.get(ids=[id1])["ids"] == []


def test_update_preserves_old_memory_when_embedding_fails(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    with RippleMem(data_dir=tmp_path, embedder=fake_embedder) as mem:
        node_id = mem.remember("Bob lives in Berlin", type="fact")
        assert node_id is not None

        fake_embedder.fail_on_text = "FAIL_TRIGGER"
        assert mem.update(node_id, "FAIL_TRIGGER update") is False

        # Old node must remain intact across stores.
        assert mem.graph.find_node(node_id) == "Bob lives in Berlin"
        assert mem.v_memory.collection.get(ids=[node_id])["ids"] == [node_id]


def test_concurrent_remember_is_thread_safe(tmp_path: Path, fake_embedder: FakeEmbedder) -> None:
    with RippleMem(data_dir=tmp_path, embedder=fake_embedder) as mem:
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                mem.remember(f"alpha_{idx} beta_{idx} gamma_{idx} delta_{idx}", type="fact")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(mem.graph) == 10
