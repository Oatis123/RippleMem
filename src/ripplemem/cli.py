"""Command-line utilities for inspecting, searching, deleting, and re-indexing RippleMem stores."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from .config import RippleMemConfig
from .embeddings import Embedder, create_embedder
from .vector import VectorMemory


def resolve_memory_dir(data_dir: Path | str | None = None) -> Path:
    """Resolve the RippleMem data directory from argument, env var, or default."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.getenv("RIPPLEMEM_DATA_DIR", "").strip()
    return Path(env_dir) if env_dir else Path("./ripplemem_data")


def _connect_sqlite(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def inspect_memory(memory_id: str, memory_dir: Path | str | None = None) -> dict[str, Any]:
    """Inspect all three storage backends for ``memory_id``."""
    root = resolve_memory_dir(memory_dir)
    info: dict[str, Any] = {
        "id": memory_id,
        "found_in_graph": False,
        "found_in_lexical": False,
        "found_in_chroma": False,
        "text": None,
        "type": None,
        "timestamp": None,
        "outgoing_edges": [],
        "incoming_edges": [],
        "chroma_collections": [],
    }

    graph_db_path = root / "graph.db"
    legacy_json_path = root / "graph.json"

    if graph_db_path.exists():
        conn = _connect_sqlite(graph_db_path)
        try:
            row = conn.execute(
                "SELECT id, data, type, timestamp FROM nodes WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if row:
                info["found_in_graph"] = True
                info["text"] = row["data"]
                info["type"] = row["type"]
                info["timestamp"] = row["timestamp"]
                info["outgoing_edges"] = [
                    [r["dst"], int(r["level"])]
                    for r in conn.execute(
                        "SELECT dst, level FROM edges WHERE src = ?",
                        (memory_id,),
                    )
                ]
            info["incoming_edges"] = [
                (r["src"], int(r["level"]), r["data"])
                for r in conn.execute(
                    """
                    SELECT e.src, e.level, n.data
                    FROM edges e
                    JOIN nodes n ON n.id = e.src
                    WHERE e.dst = ?
                    """,
                    (memory_id,),
                )
            ]
        finally:
            conn.close()
    elif legacy_json_path.exists():
        with open(legacy_json_path, encoding="utf-8") as fh:
            graph_data = json.load(fh)

        if memory_id in graph_data:
            node = graph_data[memory_id]
            info["found_in_graph"] = True
            info["text"] = node.get("data")
            info["type"] = node.get("type")
            info["timestamp"] = node.get("timestamp")
            info["outgoing_edges"] = node.get("edges", [])

        for nid, node in graph_data.items():
            if nid != memory_id:
                for edge in node.get("edges", []):
                    if edge[0] == memory_id:
                        info["incoming_edges"].append((nid, edge[1], node.get("data", "")))

    lexical_path = root / "lexical.db"
    if lexical_path.exists():
        conn = _connect_sqlite(lexical_path)
        try:
            row = conn.execute(
                "SELECT id, text, metadata FROM memory_nodes WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if row:
                info["found_in_lexical"] = True
                if not info["text"]:
                    info["text"] = row["text"]
        finally:
            conn.close()

    chroma_path = root / "db"
    if chroma_path.exists():
        import chromadb

        client = chromadb.PersistentClient(path=str(chroma_path))
        for col in client.list_collections():
            res = col.get(ids=[memory_id])
            if res and res.get("ids") and memory_id in res["ids"]:
                info["found_in_chroma"] = True
                info["chroma_collections"].append(col.name)
                if not info["text"] and res.get("documents"):
                    info["text"] = res["documents"][0]

    return info


def delete_memory_by_id(
    memory_id: str,
    memory_dir: Path | str | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Safely delete ``memory_id`` across graph.db, lexical.db, and all ChromaDB collections."""
    root = resolve_memory_dir(memory_dir)
    results: dict[str, Any] = {
        "id": memory_id,
        "dry_run": dry_run,
        "memory_dir": str(root),
        "graph_deleted": False,
        "graph_edges_pruned": 0,
        "lexical_deleted": 0,
        "chroma_deleted": {},
        "error": None,
    }

    graph_db_path = root / "graph.db"
    legacy_json_path = root / "graph.json"

    if graph_db_path.exists():
        try:
            conn = _connect_sqlite(graph_db_path)
            try:
                with conn:
                    node_existed = (
                        conn.execute(
                            "SELECT 1 FROM nodes WHERE id = ?", (memory_id,)
                        ).fetchone()
                        is not None
                    )
                    pruned_count = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM edges WHERE dst = ?", (memory_id,)
                        ).fetchone()[0]
                    )
                    results["graph_deleted"] = node_existed
                    results["graph_edges_pruned"] = pruned_count

                    if not dry_run and (node_existed or pruned_count > 0):
                        conn.execute("DELETE FROM nodes WHERE id = ?", (memory_id,))
                        conn.execute(
                            "DELETE FROM edges WHERE src = ? OR dst = ?",
                            (memory_id, memory_id),
                        )
            finally:
                conn.close()
        except Exception as exc:
            results["error"] = f"Graph error: {exc}"
    elif legacy_json_path.exists():
        try:
            with open(legacy_json_path, encoding="utf-8") as fh:
                graph_data = json.load(fh)

            node_existed = memory_id in graph_data
            pruned_count = 0

            for nid, node in graph_data.items():
                if nid != memory_id:
                    orig_edges = node.get("edges", [])
                    new_edges = [edge for edge in orig_edges if edge[0] != memory_id]
                    if len(new_edges) < len(orig_edges):
                        pruned_count += len(orig_edges) - len(new_edges)
                        node["edges"] = new_edges

            if node_existed:
                if not dry_run:
                    del graph_data[memory_id]
                results["graph_deleted"] = True

            results["graph_edges_pruned"] = pruned_count

            if not dry_run and (node_existed or pruned_count > 0):
                tmp_path = legacy_json_path.with_suffix(".json.tmp")
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    json.dump(graph_data, fh, ensure_ascii=False, indent=4)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, legacy_json_path)
        except Exception as exc:
            results["error"] = f"Graph error: {exc}"

    lexical_path = root / "lexical.db"
    if lexical_path.exists():
        try:
            conn = _connect_sqlite(lexical_path)
            try:
                with conn:
                    if dry_run:
                        cur = conn.execute(
                            "SELECT COUNT(*) FROM memory_nodes WHERE id = ?",
                            (memory_id,),
                        )
                        results["lexical_deleted"] = int(cur.fetchone()[0])
                    else:
                        cur = conn.execute(
                            "DELETE FROM memory_nodes WHERE id = ?",
                            (memory_id,),
                        )
                        results["lexical_deleted"] = cur.rowcount
            finally:
                conn.close()
        except Exception as exc:
            prev = f"{results['error']}; " if results["error"] else ""
            results["error"] = f"{prev}Lexical error: {exc}"

    chroma_path = root / "db"
    if chroma_path.exists():
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(chroma_path))
            for col in client.list_collections():
                res = col.get(ids=[memory_id])
                count_in_col = len(res.get("ids", [])) if res else 0
                if count_in_col > 0:
                    if not dry_run:
                        col.delete(ids=[memory_id])
                    results["chroma_deleted"][col.name] = count_in_col
        except Exception as exc:
            prev = f"{results['error']}; " if results["error"] else ""
            results["error"] = f"{prev}Chroma error: {exc}"

    return results


def search_memories(
    query: str,
    memory_dir: Path | str | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Substring search across graph.db and lexical.db."""
    root = resolve_memory_dir(memory_dir)
    query_lower = query.lower().strip()
    matches: dict[str, dict[str, Any]] = {}

    graph_db_path = root / "graph.db"
    legacy_json_path = root / "graph.json"

    if graph_db_path.exists():
        conn = _connect_sqlite(graph_db_path)
        try:
            pattern = f"%{query_lower}%"
            cur = conn.execute(
                """
                SELECT
                    n.id,
                    n.data,
                    n.type,
                    n.timestamp,
                    (SELECT COUNT(*) FROM edges e WHERE e.src = n.id) AS edge_count
                FROM nodes n
                WHERE lower(n.id) LIKE ? OR lower(n.data) LIKE ?
                LIMIT ?
                """,
                (pattern, pattern, limit),
            )
            for row in cur:
                nid = str(row["id"])
                matches[nid] = {
                    "id": nid,
                    "text": str(row["data"]),
                    "type": str(row["type"]),
                    "timestamp": str(row["timestamp"]),
                    "edge_count": int(row["edge_count"]),
                }
        finally:
            conn.close()
    elif legacy_json_path.exists():
        with open(legacy_json_path, encoding="utf-8") as fh:
            graph_data = json.load(fh)
        for nid, node in graph_data.items():
            data_text = str(node.get("data", ""))
            if query_lower in nid.lower() or query_lower in data_text.lower():
                matches[nid] = {
                    "id": nid,
                    "text": data_text,
                    "type": str(node.get("type", "")),
                    "timestamp": node.get("timestamp", ""),
                    "edge_count": len(node.get("edges", [])),
                }

    lexical_path = root / "lexical.db"
    if lexical_path.exists() and len(matches) < limit:
        conn = _connect_sqlite(lexical_path)
        try:
            cur = conn.execute(
                "SELECT id, text FROM memory_nodes WHERE id LIKE ? OR text LIKE ?",
                (f"%{query}%", f"%{query}%"),
            )
            for row in cur:
                nid = row["id"]
                if nid not in matches:
                    matches[nid] = {
                        "id": nid,
                        "text": row["text"],
                        "type": "lexical",
                        "timestamp": "",
                        "edge_count": 0,
                    }
        finally:
            conn.close()

    return list(matches.values())[:limit]


def list_recent_memories(
    memory_dir: Path | str | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """List the most recent memories stored in graph.db."""
    root = resolve_memory_dir(memory_dir)
    graph_db_path = root / "graph.db"
    legacy_json_path = root / "graph.json"

    if graph_db_path.exists():
        conn = _connect_sqlite(graph_db_path)
        try:
            cur = conn.execute(
                """
                SELECT
                    n.id,
                    n.data,
                    n.type,
                    n.timestamp,
                    (SELECT COUNT(*) FROM edges e WHERE e.src = n.id) AS edge_count
                FROM nodes n
                ORDER BY n.timestamp DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [
                {
                    "id": str(row["id"]),
                    "text": str(row["data"]),
                    "type": str(row["type"]),
                    "timestamp": str(row["timestamp"]),
                    "edge_count": int(row["edge_count"]),
                }
                for row in cur
            ]
        finally:
            conn.close()

    if not legacy_json_path.exists():
        return []

    with open(legacy_json_path, encoding="utf-8") as fh:
        graph_data = json.load(fh)

    items = [
        {
            "id": nid,
            "text": str(node.get("data", "")),
            "type": str(node.get("type", "")),
            "timestamp": str(node.get("timestamp", "")),
            "edge_count": len(node.get("edges", [])),
        }
        for nid, node in graph_data.items()
    ]
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    return items[:limit]


def _load_nodes_for_reindex(graph_path: Path) -> list[tuple[str, str, str, str]]:
    """Load ``(id, data, type, timestamp)`` tuples from ``graph.db`` or legacy ``graph.json``."""
    if graph_path.exists() and graph_path.suffix != ".json":
        conn = _connect_sqlite(graph_path)
        try:
            return [
                (str(r["id"]), str(r["data"]), str(r["type"]), str(r["timestamp"]))
                for r in conn.execute("SELECT id, data, type, timestamp FROM nodes")
            ]
        finally:
            conn.close()

    legacy_path = graph_path if graph_path.suffix == ".json" else graph_path.with_suffix(".json")
    if legacy_path.exists():
        raw_nodes = json.loads(legacy_path.read_text(encoding="utf-8"))
        return [
            (
                str(nid),
                str(info.get("data", "")),
                str(info.get("type", "fact")),
                str(info.get("timestamp", "")),
            )
            for nid, info in raw_nodes.items()
        ]

    raise FileNotFoundError(f"Graph database not found: {graph_path}")


def reindex_vectors(
    memory_dir: Path | str | None = None,
    *,
    config: RippleMemConfig | None = None,
    embedder: Embedder | None = None,
    batch_size: int = 32,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Re-index all nodes from graph.db into the configured ChromaDB embedding collection."""
    cfg = config if config is not None else RippleMemConfig(data_dir=resolve_memory_dir(memory_dir))
    assert cfg.graph_path is not None and cfg.vector_db_path is not None

    raw_nodes = _load_nodes_for_reindex(Path(cfg.graph_path))
    total = len(raw_nodes)
    if dry_run:
        return 0, total

    active_embedder = embedder if embedder is not None else create_embedder(cfg)
    v_memory = VectorMemory(
        embedder=active_embedder,
        db_path=cfg.vector_db_path,
        collection_name=cfg.collection_name,
    )
    existing_ids = set(v_memory.collection.get(include=[]).get("ids", []))

    pending: list[tuple[str, str, dict[str, Any]]] = []
    skipped = 0
    for node_id, raw_text, node_type, timestamp in raw_nodes:
        if node_id in existing_ids:
            skipped += 1
            continue
        text = raw_text.strip()
        if not text:
            skipped += 1
            continue
        metadata = {
            "type": node_type or "fact",
            "timestamp": timestamp,
        }
        pending.append((node_id, text, metadata))

    if not pending:
        return 0, skipped

    indexed = 0
    for start in range(0, len(pending), max(1, batch_size)):
        chunk = pending[start : start + max(1, batch_size)]
        ids = [item[0] for item in chunk]
        texts = [item[1] for item in chunk]
        metas = [item[2] for item in chunk]
        embeddings = active_embedder.embed_passages(texts)
        v_memory.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metas,
        )
        indexed += len(chunk)

    return indexed, skipped


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ripplemem",
        description="Inspect, search, delete, and re-index RippleMem memory stores.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to the RippleMem data directory (defaults to RIPPLEMEM_DATA_DIR or ./ripplemem_data).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser("list", help="List recent memories.")
    p_list.add_argument("--limit", type=int, default=20)

    p_search = subparsers.add_parser("search", help="Search memories by text or ID substring.")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=20)

    p_inspect = subparsers.add_parser("inspect", help="Inspect a single memory across all stores.")
    p_inspect.add_argument("memory_id")

    p_delete = subparsers.add_parser("delete", help="Delete a memory across all stores.")
    p_delete.add_argument("memory_id")
    p_delete.add_argument("--dry-run", action="store_true")
    p_delete.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt.")

    p_reindex = subparsers.add_parser(
        "reindex",
        help="Re-index graph.db nodes into a target embedding model collection.",
    )
    p_reindex.add_argument("--provider", default=None, help="ollama | openrouter | openai | openai_compatible")
    p_reindex.add_argument("--model", default=None, help="Embedding model ID.")
    p_reindex.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    p_reindex.add_argument("--batch-size", type=int, default=32)
    p_reindex.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    memory_dir = resolve_memory_dir(args.data_dir)

    if args.command == "list":
        items = list_recent_memories(memory_dir, limit=args.limit)
        if not items:
            print(f"No memories found in {memory_dir}.")
            return 0
        for item in items:
            print(f"[{item['id']}] ({item['type']}, {item['timestamp']}, edges={item['edge_count']}) {item['text']}")
        return 0

    if args.command == "search":
        matches = search_memories(args.query, memory_dir, limit=args.limit)
        if not matches:
            print(f"No matches for {args.query!r}.")
            return 0
        for item in matches:
            print(f"[{item['id']}] ({item['type']}, edges={item['edge_count']}) {item['text']}")
        return 0

    if args.command == "inspect":
        info = inspect_memory(args.memory_id, memory_dir)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.command == "delete":
        if not args.dry_run and not args.yes:
            info = inspect_memory(args.memory_id, memory_dir)
            print(f"Target: [{args.memory_id}] {info.get('text')!r}")
            confirm = input("Delete from graph, lexical DB, and ChromaDB? [y/N]: ").strip().lower()
            if confirm not in ("y", "yes"):
                print("Aborted.")
                return 0
        res = delete_memory_by_id(args.memory_id, memory_dir, dry_run=args.dry_run)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 1 if res.get("error") else 0

    if args.command == "reindex":
        cfg = RippleMemConfig(
            data_dir=memory_dir,
            embedding_provider=args.provider,
            embedding_model=args.model,
            embedding_base_url=args.base_url,
        )
        indexed, skipped = reindex_vectors(
            memory_dir,
            config=cfg,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
        prefix = "[dry-run] " if args.dry_run else ""
        print(
            f"{prefix}Reindex complete (provider={cfg.embedding_provider}, "
            f"model={cfg.embedding_model}): indexed={indexed}, skipped={skipped}."
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
