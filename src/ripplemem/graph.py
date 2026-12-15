"""Weighted associative memory graph with atomic persistence and 2-hop ripple recall."""

from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("ripplemem.graph")


class Node:
    """Single memory node with undirected weighted edges (level 1, 2, or 3)."""

    def __init__(self, data: str, type: str, timestamp: str) -> None:
        self.data = data
        self.type = type
        self.timestamp = timestamp
        self.edges: list[tuple[str, int]] = []

    def add_edge(self, target_id: str, level: int) -> None:
        """Add or update an edge to target_id with strength level (1..3)."""
        self.edges = [edge for edge in self.edges if edge[0] != target_id]
        self.edges.append((target_id, level))


class Graph:
    """JSON-backed associative memory graph.

    Strong edges (level 3) propagate recall one extra hop ("ripple" effect),
    while weighted sampling balances relevance with associative variety.
    """

    def __init__(self, nodes_file_path: str | Path) -> None:
        self.nodes_file_path = Path(nodes_file_path)
        self._nodes: dict[str, Node] = {}
        self._load_nodes()

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def nodes(self) -> dict[str, Node]:
        """Direct read access to the internal node mapping."""
        return self._nodes

    def _load_nodes(self) -> None:
        if not self.nodes_file_path.exists():
            return

        try:
            with open(self.nodes_file_path, encoding="utf-8") as fh:
                raw_data = json.load(fh)

            for node_id, info in raw_data.items():
                node = Node(
                    data=info["data"],
                    type=info["type"],
                    timestamp=info["timestamp"],
                )
                node.edges = [(edge[0], int(edge[1])) for edge in info.get("edges", [])]
                self._nodes[node_id] = node
        except Exception as exc:
            # Quarantine the broken file so the next save never silently overwrites it.
            backup_path = Path(f"{self.nodes_file_path}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
            try:
                os.replace(self.nodes_file_path, backup_path)
                logger.error(
                    "Memory graph load failed (%s). Corrupt file moved to %s; starting empty.",
                    exc,
                    backup_path,
                )
            except OSError as move_err:
                logger.error(
                    "Memory graph load failed (%s) and backup failed (%s).",
                    exc,
                    move_err,
                )
            self._nodes = {}

    def save_nodes(self) -> None:
        """Atomically persist all graph nodes and edges to disk."""
        try:
            self.nodes_file_path.parent.mkdir(parents=True, exist_ok=True)
            export_data = {
                node_id: {
                    "data": node.data,
                    "type": node.type,
                    "timestamp": node.timestamp,
                    "edges": [list(edge) for edge in node.edges],
                }
                for node_id, node in self._nodes.items()
            }

            tmp_path = Path(f"{self.nodes_file_path}.tmp")
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(export_data, fh, ensure_ascii=False, indent=4)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.nodes_file_path)
        except Exception as exc:
            logger.error("Memory graph save failed: %s", exc)

    def add_node(self, node: Node, id: str) -> None:
        self._nodes[id] = node

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def add_edge(self, from_id: str, to_id: str, level: int) -> None:
        if from_id in self._nodes and to_id in self._nodes:
            self._nodes[from_id].add_edge(to_id, level)
            self._nodes[to_id].add_edge(from_id, level)

    def find_node(self, node_id: str) -> str:
        return self._nodes[node_id].data

    def find_neighbours(self, node_id: str, count: int) -> list[str]:
        """Sample up to ``count`` associated memories via weighted 1-hop and 2-hop traversal."""
        if node_id not in self._nodes or count <= 0:
            return []

        node = self._nodes[node_id]
        weighted_pool: list[str] = []

        for neigh_id, level in node.edges:
            if neigh_id not in self._nodes:
                continue

            neighbour_node = self._nodes[neigh_id]
            for _ in range(max(1, level)):
                weighted_pool.append(neighbour_node.data)

            # Strong connections (level 3) ripple out to second-order neighbours.
            if level == 3:
                for sec_id, sec_level in neighbour_node.edges:
                    if sec_id not in self._nodes or sec_id == node_id:
                        continue
                    second_node = self._nodes[sec_id]
                    for _ in range(max(0, sec_level - 1)):
                        weighted_pool.append(second_node.data)

        recalled: list[str] = []
        for _ in range(count):
            if not weighted_pool:
                break
            picked = random.choice(weighted_pool)
            recalled.append(picked)
            weighted_pool = [item for item in weighted_pool if item != picked]

        return recalled

    def delete(self, node_id: str) -> bool:
        """Delete a node and prune all incoming edges from remaining nodes."""
        if node_id not in self._nodes:
            return False

        try:
            for other_node in self._nodes.values():
                other_node.edges = [edge for edge in other_node.edges if edge[0] != node_id]
            del self._nodes[node_id]
            self.save_nodes()
            return True
        except Exception as exc:
            logger.error("Graph delete error for %s: %s", node_id, exc)
            return False

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Return a serializable ``{"nodes": [...], "links": [...]}`` view of the graph."""
        nodes: list[dict[str, Any]] = []
        links: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for node_id, node in self._nodes.items():
            nodes.append(
                {
                    "id": node_id,
                    "text": node.data,
                    "type": node.type,
                    "timestamp": node.timestamp,
                }
            )
            for to_id, level in node.edges:
                pair = (node_id, to_id) if node_id < to_id else (to_id, node_id)
                if pair in seen or to_id not in self._nodes:
                    continue
                seen.add(pair)
                links.append({"source": node_id, "target": to_id, "level": level})

        return {"nodes": nodes, "links": links}
