"""Tests for RippleMem CLI utilities: inspect, search, list, delete, and reindex."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from conftest import FakeEmbedder

from ripplemem import RippleMem
from ripplemem.cli import (
    delete_memory_by_id,
    inspect_memory,
    list_recent_memories,
    main,
    reindex_vectors,
    search_memories,
)


def _seed_store(tmp_path: Path, embedder: FakeEmbedder) -> list[str]:
    with RippleMem(data_dir=tmp_path, embedder=embedder) as mem:
        id1 = mem.remember("Alice dislikes olives", type="fact")
        id2 = mem.remember("Alice prefers Italian pasta and olive oil", type="fact")
        id3 = mem.remember("Bob enjoys jazz concerts", type="fact")
        assert id1 and id2 and id3
        return [id1, id2, id3]


def test_inspect_search_list_and_delete(tmp_path: Path, fake_embedder: FakeEmbedder) -> None:
    id1, id2, _ = _seed_store(tmp_path, fake_embedder)

    info = inspect_memory(id1, tmp_path)
    assert info["found_in_graph"] is True
    assert info["found_in_lexical"] is True
    assert info["found_in_chroma"] is True
    assert info["text"] == "Alice dislikes olives"

    matches = search_memories("olives", tmp_path)
    assert len(matches) == 1
    assert matches[0]["id"] == id1

    recent = list_recent_memories(tmp_path, limit=2)
    assert len(recent) == 2

    # Dry-run delete makes no modifications.
    dry = delete_memory_by_id(id1, tmp_path, dry_run=True)
    assert dry["graph_deleted"] is True
    assert dry["lexical_deleted"] == 1
    assert inspect_memory(id1, tmp_path)["found_in_graph"] is True

    # Real delete removes node across all three backends and prunes edges.
    real = delete_memory_by_id(id1, tmp_path, dry_run=False)
    assert real["graph_deleted"] is True
    assert real["lexical_deleted"] == 1
    assert real["error"] is None

    graph_conn = sqlite3.connect(tmp_path / "graph.db")
    try:
        assert graph_conn.execute("SELECT COUNT(*) FROM nodes WHERE id = ?", (id1,)).fetchone()[0] == 0
        assert (
            graph_conn.execute(
                "SELECT COUNT(*) FROM edges WHERE src = ? OR dst = ?", (id1, id1)
            ).fetchone()[0]
            == 0
        )
        assert graph_conn.execute("SELECT COUNT(*) FROM nodes WHERE id = ?", (id2,)).fetchone()[0] == 1
    finally:
        graph_conn.close()

    conn = sqlite3.connect(tmp_path / "lexical.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM memory_nodes WHERE id = ?", (id1,)).fetchone()[0] == 0
    finally:
        conn.close()


def test_reindex_into_new_embedding_collection(tmp_path: Path) -> None:
    old_embedder = FakeEmbedder(key="old_model")
    _seed_store(tmp_path, old_embedder)

    new_embedder = FakeEmbedder(key="new_model")
    indexed, skipped = reindex_vectors(tmp_path, embedder=new_embedder, batch_size=2)
    assert indexed == 3
    assert skipped == 0

    # Re-running reindex is idempotent.
    indexed2, skipped2 = reindex_vectors(tmp_path, embedder=new_embedder)
    assert indexed2 == 0
    assert skipped2 == 3


def test_cli_entrypoints(tmp_path: Path, fake_embedder: FakeEmbedder, capsys) -> None:
    id1, _, _ = _seed_store(tmp_path, fake_embedder)

    assert main(["--data-dir", str(tmp_path), "list", "--limit", "5"]) == 0
    assert "Alice dislikes olives" in capsys.readouterr().out

    assert main(["--data-dir", str(tmp_path), "search", "jazz"]) == 0
    assert "Bob enjoys jazz concerts" in capsys.readouterr().out

    assert main(["--data-dir", str(tmp_path), "inspect", id1]) == 0
    assert '"found_in_graph": true' in capsys.readouterr().out

    assert main(["--data-dir", str(tmp_path), "delete", id1, "--yes"]) == 0
    assert '"graph_deleted": true' in capsys.readouterr().out
