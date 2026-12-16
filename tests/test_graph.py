"""Unit tests for the SQLite-backed weighted associative Graph store."""

from __future__ import annotations

import json
from pathlib import Path

from ripplemem.graph import Graph, Node


def test_graph_save_reload_and_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "graph.db"
    with Graph(path) as g:
        g.add_node(Node("Alice likes espresso", "fact", "2026-01-01 10:00:00"), "n1")
        g.add_node(Node("Alice owns an espresso grinder", "fact", "2026-01-01 10:05:00"), "n2")
        g.add_edge("n1", "n2", level=3)
        g.save_nodes()

        journal_mode = g.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"

    with Graph(path) as reloaded:
        assert len(reloaded) == 2
        assert reloaded.find_node("n1") == "Alice likes espresso"

        snap = reloaded.snapshot()
        assert len(snap["nodes"]) == 2
        assert len(snap["links"]) == 1
        assert snap["links"][0]["level"] == 3


def test_graph_two_hop_ripple_requires_level_3(tmp_path: Path) -> None:
    with Graph(tmp_path / "graph.db") as g:
        g.add_node(Node("Anchor", "fact", "2026-01-01 00:00:00"), "a")
        g.add_node(Node("Strong neighbour", "fact", "2026-01-01 00:01:00"), "b")
        g.add_node(Node("Second hop memory", "fact", "2026-01-01 00:02:00"), "c")
        g.add_node(Node("Weak neighbour", "fact", "2026-01-01 00:03:00"), "d")
        g.add_node(Node("Unreachable hop", "fact", "2026-01-01 00:04:00"), "e")

        g.add_edge("a", "b", level=3)
        g.add_edge("b", "c", level=2)
        g.add_edge("a", "d", level=1)
        g.add_edge("d", "e", level=3)

        recalled = set(g.find_neighbours("a", count=10))
        assert "Strong neighbour" in recalled
        assert "Second hop memory" in recalled
        assert "Weak neighbour" in recalled
        assert "Unreachable hop" not in recalled


def test_graph_corrupt_db_is_quarantined(tmp_path: Path) -> None:
    path = tmp_path / "graph.db"
    path.write_text("not a valid sqlite database", encoding="utf-8")

    with Graph(path) as g:
        assert len(g) == 0
        backups = list(tmp_path.glob("graph.db.corrupt-*"))
        assert len(backups) == 1


def test_graph_auto_migrates_legacy_json(tmp_path: Path) -> None:
    legacy = tmp_path / "graph.json"
    legacy.write_text(
        json.dumps(
            {
                "n1": {
                    "data": "Legacy fact one",
                    "type": "fact",
                    "timestamp": "2026-01-01 10:00:00",
                    "edges": [["n2", 3]],
                },
                "n2": {
                    "data": "Legacy fact two",
                    "type": "fact",
                    "timestamp": "2026-01-01 10:05:00",
                    "edges": [["n1", 3]],
                },
            }
        ),
        encoding="utf-8",
    )

    with Graph(tmp_path / "graph.db") as g:
        assert len(g) == 2
        assert g.find_node("n1") == "Legacy fact one"
        assert g.find_neighbours("n1", count=5) == ["Legacy fact two"]
        assert not legacy.exists()
        assert (tmp_path / "graph.json.migrated").exists()


def test_graph_corrupt_legacy_json_is_quarantined(tmp_path: Path) -> None:
    legacy = tmp_path / "graph.json"
    legacy.write_text("{not valid json", encoding="utf-8")

    with Graph(tmp_path / "graph.db") as g:
        assert len(g) == 0
        backups = list(tmp_path.glob("graph.json.corrupt-*"))
        assert len(backups) == 1


def test_graph_delete_prunes_incoming_edges(tmp_path: Path) -> None:
    path = tmp_path / "graph.db"
    with Graph(path) as g:
        g.add_node(Node("A", "fact", "2026-01-01 00:00:00"), "a")
        g.add_node(Node("B", "fact", "2026-01-01 00:01:00"), "b")
        g.add_edge("a", "b", level=2)

        assert g.delete("a") is True
        assert "a" not in g.nodes
        assert g.nodes["b"].edges == []


def test_graph_add_node_with_edges_and_random_node(tmp_path: Path) -> None:
    with Graph(tmp_path / "graph.db") as g:
        g.add_node(Node("Base node", "fact", "2026-01-01 00:00:00"), "n1")
        g.add_node_with_edges(
            "n2",
            Node("Linked event", "event", "2026-01-01 00:01:00"),
            [("n1", 3), ("missing", 2)],
        )
        assert len(g) == 2
        assert g.get_node("n2") is not None
        assert g.get_node("n2").edges == [("n1", 3)]  # type: ignore[union-attr]
        assert g.get_node("n1").edges == [("n2", 3)]  # type: ignore[union-attr]

        rand_event = g.random_node("event")
        assert rand_event is not None and rand_event["id"] == "n2"
        assert g.random_node("unknown") is None
