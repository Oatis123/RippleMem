"""Weighted associative memory graph backed by SQLite (WAL mode) with 2-hop ripple recall."""

from __future__ import annotations

import json
import logging
import os
import random
import sqlite3
from datetime import datetime
from pathlib import Path
from types import TracebackType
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
    """SQLite (WAL) backed associative memory graph.

    Strong edges (level 3) propagate recall one extra hop ("ripple" effect),
    while weighted sampling balances relevance with associative variety.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        nodes_file_path: str | Path | None = None,
    ) -> None:
        raw_path = db_path if db_path is not None else nodes_file_path
        if raw_path is None:
            raise TypeError("Graph requires a 'db_path' argument.")

        self.db_path = Path(raw_path)
        self.nodes_file_path = self.db_path  # Backward-compatible alias.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = self._open_connection()
        self._maybe_migrate_legacy_json()

    def _open_connection(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._init_schema(conn)
            return conn
        except sqlite3.DatabaseError as exc:
            try:
                conn.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            self._quarantine_file(self.db_path, exc)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._init_schema(conn)
            return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    type TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nodes_timestamp ON nodes(timestamp DESC);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edges (
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    PRIMARY KEY (src, dst),
                    FOREIGN KEY (src) REFERENCES nodes(id) ON DELETE CASCADE,
                    FOREIGN KEY (dst) REFERENCES nodes(id) ON DELETE CASCADE
                ) WITHOUT ROWID;
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);")

    @staticmethod
    def _quarantine_file(path: Path, exc: Exception) -> None:
        backup_path = Path(f"{path}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
        try:
            os.replace(path, backup_path)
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

    def _maybe_migrate_legacy_json(self) -> None:
        """Auto-migrate a sibling ``graph.json`` when initializing an empty SQLite graph."""
        if self.db_path.suffix == ".json":
            return
        legacy_path = self.db_path.with_suffix(".json")
        if not legacy_path.exists() or len(self) > 0:
            return

        try:
            with open(legacy_path, encoding="utf-8") as fh:
                raw_data = json.load(fh)
            if not isinstance(raw_data, dict):
                raise ValueError("Legacy graph.json root must be a JSON object.")

            node_rows: list[tuple[str, str, str, str]] = []
            valid_ids = set(raw_data.keys())
            edge_rows: list[tuple[str, str, int]] = []

            for node_id, info in raw_data.items():
                node_rows.append(
                    (
                        str(node_id),
                        str(info["data"]),
                        str(info["type"]),
                        str(info["timestamp"]),
                    )
                )
                for edge in info.get("edges", []):
                    target_id = str(edge[0])
                    if target_id in valid_ids and target_id != node_id:
                        level = int(edge[1])
                        edge_rows.append((str(node_id), target_id, level))
                        edge_rows.append((target_id, str(node_id), level))

            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO nodes (id, data, type, timestamp) VALUES (?, ?, ?, ?)",
                    node_rows,
                )
                self.conn.executemany(
                    """
                    INSERT INTO edges (src, dst, level) VALUES (?, ?, ?)
                    ON CONFLICT(src, dst) DO UPDATE SET level = MAX(edges.level, excluded.level)
                    """,
                    edge_rows,
                )

            migrated_path = Path(f"{legacy_path}.migrated")
            os.replace(legacy_path, migrated_path)
            logger.info(
                "Migrated %d nodes from %s to %s (legacy file archived to %s).",
                len(node_rows),
                legacy_path,
                self.db_path,
                migrated_path,
            )
        except Exception as exc:
            self._quarantine_file(legacy_path, exc)

    def __len__(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()
        return int(row[0]) if row else 0

    @property
    def nodes(self) -> dict[str, Node]:
        """Materialize all nodes and their edges as a dict (primarily for inspection/tests)."""
        result: dict[str, Node] = {}
        for row in self.conn.execute("SELECT id, data, type, timestamp FROM nodes"):
            result[row["id"]] = Node(
                data=row["data"],
                type=row["type"],
                timestamp=row["timestamp"],
            )
        for row in self.conn.execute("SELECT src, dst, level FROM edges"):
            node = result.get(row["src"])
            if node is not None:
                node.edges.append((row["dst"], int(row["level"])))
        return result

    def save_nodes(self) -> None:
        """Ensure any pending transaction is committed (no-op in auto-committed SQLite mode)."""
        self.conn.commit()

    def add_node(self, node: Node, id: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO nodes (id, data, type, timestamp) VALUES (?, ?, ?, ?)",
                (id, node.data, node.type, node.timestamp),
            )

    def add_node_with_edges(
        self,
        node_id: str,
        node: Node,
        edges: list[tuple[str, int]],
    ) -> None:
        """Atomically insert a node and all of its undirected edges in a single transaction."""
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO nodes (id, data, type, timestamp) VALUES (?, ?, ?, ?)",
                (node_id, node.data, node.type, node.timestamp),
            )
            if not edges:
                return

            # Deduplicate target IDs while preserving the latest level (matches add_edge semantics).
            resolved: dict[str, int] = {}
            for target_id, level in edges:
                if target_id != node_id:
                    resolved[target_id] = int(level)
            if not resolved:
                return

            placeholders = ",".join("?" for _ in resolved)
            existing = {
                row[0]
                for row in self.conn.execute(
                    f"SELECT id FROM nodes WHERE id IN ({placeholders})",
                    tuple(resolved.keys()),
                )
            }
            edge_rows: list[tuple[str, str, int]] = []
            for target_id, level in resolved.items():
                if target_id in existing:
                    edge_rows.append((node_id, target_id, level))
                    edge_rows.append((target_id, node_id, level))

            if edge_rows:
                self.conn.executemany(
                    """
                    INSERT INTO edges (src, dst, level) VALUES (?, ?, ?)
                    ON CONFLICT(src, dst) DO UPDATE SET level = excluded.level
                    """,
                    edge_rows,
                )

    def get_node(self, node_id: str) -> Node | None:
        row = self.conn.execute(
            "SELECT data, type, timestamp FROM nodes WHERE id = ?",
            (node_id,),
        ).fetchone()
        if row is None:
            return None
        node = Node(data=row["data"], type=row["type"], timestamp=row["timestamp"])
        edge_rows = self.conn.execute(
            "SELECT dst, level FROM edges WHERE src = ?",
            (node_id,),
        ).fetchall()
        node.edges = [(r["dst"], int(r["level"])) for r in edge_rows]
        return node

    def add_edge(self, from_id: str, to_id: str, level: int) -> None:
        if from_id == to_id:
            return
        with self.conn:
            existing = self.conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE id IN (?, ?)",
                (from_id, to_id),
            ).fetchone()[0]
            if existing == 2:
                lvl = int(level)
                self.conn.executemany(
                    """
                    INSERT INTO edges (src, dst, level) VALUES (?, ?, ?)
                    ON CONFLICT(src, dst) DO UPDATE SET level = excluded.level
                    """,
                    [(from_id, to_id, lvl), (to_id, from_id, lvl)],
                )

    def find_node(self, node_id: str) -> str:
        row = self.conn.execute(
            "SELECT data FROM nodes WHERE id = ?",
            (node_id,),
        ).fetchone()
        if row is None:
            raise KeyError(node_id)
        return str(row["data"])

    def find_neighbours(self, node_id: str, count: int) -> list[str]:
        """Sample up to ``count`` associated memories via weighted 1-hop and 2-hop traversal."""
        if count <= 0:
            return []

        first_hop = self.conn.execute(
            """
            SELECT e.dst, e.level, n.data
            FROM edges e
            JOIN nodes n ON n.id = e.dst
            WHERE e.src = ?
            """,
            (node_id,),
        ).fetchall()
        if not first_hop:
            return []

        weights: dict[str, int] = {}
        strong_ids: list[str] = []

        for row in first_hop:
            data = str(row["data"])
            level = int(row["level"])
            weights[data] = weights.get(data, 0) + max(1, level)
            if level == 3:
                strong_ids.append(str(row["dst"]))

        # Strong connections (level 3) ripple out to second-order neighbours.
        if strong_ids:
            placeholders = ",".join("?" for _ in strong_ids)
            second_hop = self.conn.execute(
                f"""
                SELECT e.level, n.data
                FROM edges e
                JOIN nodes n ON n.id = e.dst
                WHERE e.src IN ({placeholders}) AND e.dst != ? AND e.level > 1
                """,
                (*strong_ids, node_id),
            ).fetchall()
            for row in second_hop:
                data = str(row["data"])
                add_w = max(0, int(row["level"]) - 1)
                if add_w > 0:
                    weights[data] = weights.get(data, 0) + add_w

        if not weights:
            return []

        recalled: list[str] = []
        items = list(weights.keys())
        item_weights = [weights[k] for k in items]
        total_weight = sum(item_weights)

        for _ in range(min(count, len(items))):
            if total_weight <= 0:
                break
            r = random.randrange(total_weight)
            acc = 0
            picked_idx = 0
            for idx, w in enumerate(item_weights):
                acc += w
                if r < acc:
                    picked_idx = idx
                    break
            recalled.append(items.pop(picked_idx))
            total_weight -= item_weights.pop(picked_idx)

        return recalled

    def random_node(self, type: str = "fact") -> dict[str, Any] | None:
        """Return a random memory node matching ``type``, or ``None``."""
        row = self.conn.execute(
            """
            SELECT id, data, type, timestamp
            FROM nodes
            WHERE type = ?
            ORDER BY RANDOM()
            LIMIT 1
            """,
            (type,),
        ).fetchone()
        if row is None:
            return None
        return {
            "id": str(row["id"]),
            "text": str(row["data"]),
            "type": str(row["type"]),
            "timestamp": str(row["timestamp"]),
        }

    def delete(self, node_id: str) -> bool:
        """Delete a node; foreign-key cascade prunes all incident edges automatically."""
        try:
            with self.conn:
                cur = self.conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
            return cur.rowcount > 0
        except Exception as exc:
            logger.error("Graph delete error for %s: %s", node_id, exc)
            return False

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Return a serializable ``{"nodes": [...], "links": [...]}`` view of the graph."""
        nodes = [
            {
                "id": str(row["id"]),
                "text": str(row["data"]),
                "type": str(row["type"]),
                "timestamp": str(row["timestamp"]),
            }
            for row in self.conn.execute("SELECT id, data, type, timestamp FROM nodes")
        ]
        links = [
            {
                "source": str(row["src"]),
                "target": str(row["dst"]),
                "level": int(row["level"]),
            }
            for row in self.conn.execute(
                "SELECT src, dst, level FROM edges WHERE src < dst"
            )
        ]
        return {"nodes": nodes, "links": links}

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def __enter__(self) -> Graph:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
