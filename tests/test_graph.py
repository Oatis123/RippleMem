"""Unit tests for the weighted associative Graph store."""

from __future__ import annotations

from pathlib import Path

from ripplemem.graph import Graph, Node


def test_graph_save_reload_and_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    g = Graph(path)
    g.add_node(Node("Alice likes espresso", "fact", "2026-01-01 10:00:00"), "n1")
    g.add_node(Node("Alice owns an espresso grinder", "fact", "2026-01-01 10:05:00"), "n2")
    g.add_edge("n1", "n2", level=3)
    g.save_nodes()

    reloaded = Graph(path)
    assert len(reloaded) == 2
    assert reloaded.find_node("n1") == "Alice likes espresso"

    snap = reloaded.snapshot()
    assert len(snap["nodes"]) == 2
    assert len(snap["links"]) == 1
    assert snap["links"][0]["level"] == 3


def test_graph_two_hop_ripple_requires_level_3(tmp_path: Path) -> None:
    g = Graph(tmp_path / "graph.json")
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


def test_graph_corrupt_file_is_quarantined(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    path.write_text("{not valid json", encoding="utf-8")

    g = Graph(path)
    assert len(g) == 0
    backups = list(tmp_path.glob("graph.json.corrupt-*"))
    assert len(backups) == 1


def test_graph_delete_prunes_incoming_edges(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    g = Graph(path)
    g.add_node(Node("A", "fact", "2026-01-01 00:00:00"), "a")
    g.add_node(Node("B", "fact", "2026-01-01 00:01:00"), "b")
    g.add_edge("a", "b", level=2)
    g.save_nodes()

    assert g.delete("a") is True
    assert "a" not in g.nodes
    assert g.nodes["b"].edges == []
