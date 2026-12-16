"""SQLite FTS5 lexical memory store with BM25 pre-filtering and Dice similarity."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("ripplemem.lexical")

# Reserved SQLite FTS5 boolean operators that must never appear bare in a MATCH query.
_FTS5_RESERVED = frozenset({"and", "or", "not", "near"})

DEFAULT_STOP_WORDS: frozenset[str] = frozenset(
    {
        # English
        "this", "that", "with", "from", "have", "just", "what", "when", "they",
        "them", "their", "there", "here", "about", "which", "would", "could",
        "should", "been", "were", "was", "are", "is", "the", "and", "for", "you",
        "your", "his", "her", "him", "she", "our", "not", "but", "all", "any",
        "can", "has", "had", "does", "did", "will", "into", "than", "then",
        "also", "only", "very", "some", "more", "most", "such", "each", "other",
        "being", "because", "while", "where", "who", "whom", "whose", "its",
        # Russian
        "это", "как", "что", "чтобы", "когда", "где", "кто", "кого", "кому",
        "свой", "своя", "свои", "своё", "его", "её", "их", "меня", "тебя",
        "него", "неё", "них", "был", "была", "было", "были", "есть", "будет",
        "уже", "ещё", "еще", "очень", "просто", "только", "также", "тоже",
        "или", "либо", "если", "то", "не", "ни", "на", "в", "во", "из", "от",
        "до", "по", "за", "под", "над", "при", "про", "для", "без", "через",
        "себя", "себе", "собой", "мне", "тебе", "нам", "вам", "нас", "вас",
    }
)


class LexicalMemory:
    """FTS5-backed lexical index for finding keyword-overlapping associative links."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        threshold: float = 0.35,
        default_limit: int = 3,
        stop_words: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.threshold = threshold
        self.default_limit = default_limit
        self.stop_words: frozenset[str] = (
            frozenset(stop_words) if stop_words is not None else DEFAULT_STOP_WORDS
        )

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        with self.conn:
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_nodes
                USING fts5(id UNINDEXED, text, metadata UNINDEXED);
                """
            )

    def _tokenize(self, text: str) -> list[str]:
        words = re.findall(r"[а-яёa-z0-9]{3,}", text.lower())
        return [w for w in words if w not in self.stop_words and w not in _FTS5_RESERVED]

    def _generate_match_query(self, text: str) -> str:
        tokens = self._tokenize(text)
        if not tokens:
            return ""
        sorted_tokens = sorted(set(tokens), key=len, reverse=True)[:8]
        return " OR ".join(sorted_tokens)

    @staticmethod
    def _dice_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
        if not tokens_a or not tokens_b:
            return 0.0
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        intersection = len(set_a & set_b)
        if intersection == 0:
            return 0.0
        return (2.0 * intersection) / (len(set_a) + len(set_b))

    def remember(
        self,
        node_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        *,
        limit: int | None = None,
        threshold: float | None = None,
    ) -> list[tuple[str, float]]:
        """Insert a memory into FTS5 and return lexically similar existing node IDs."""
        eff_limit = limit if limit is not None else self.default_limit
        eff_threshold = threshold if threshold is not None else self.threshold

        similarities: list[tuple[str, float]] = []
        tokens = self._tokenize(text)
        match_query = self._generate_match_query(text)

        if match_query:
            try:
                cursor = self.conn.execute(
                    """
                    SELECT id, text, bm25(memory_nodes) as rank
                    FROM memory_nodes
                    WHERE text MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (match_query, eff_limit * 4),
                )
                candidates: list[tuple[str, float]] = []
                for row in cursor:
                    other_tokens = self._tokenize(row["text"])
                    sim = self._dice_similarity(tokens, other_tokens)
                    if sim >= eff_threshold:
                        candidates.append((row["id"], round(sim, 4)))

                candidates.sort(key=lambda pair: pair[1], reverse=True)
                similarities = candidates[:eff_limit]
            except Exception as exc:
                logger.error("FTS5 search error: %s", exc)

        meta = dict(metadata) if metadata else {}
        meta.setdefault("created_at", str(time.time()))

        with self.conn:
            self.conn.execute(
                "INSERT INTO memory_nodes (id, text, metadata) VALUES (?, ?, ?)",
                (node_id, text, json.dumps(meta, ensure_ascii=False)),
            )

        return similarities

    def delete(self, node_id: str) -> bool:
        try:
            with self.conn:
                self.conn.execute("DELETE FROM memory_nodes WHERE id = ?", (node_id,))
            return True
        except Exception as exc:
            logger.error("FTS5 delete error for %s: %s", node_id, exc)
            return False

    def update(self, node_id: str, new_text: str, metadata: dict[str, Any] | None = None) -> bool:
        try:
            meta = dict(metadata) if metadata else {}
            with self.conn:
                self.conn.execute(
                    "UPDATE memory_nodes SET text = ?, metadata = ? WHERE id = ?",
                    (new_text, json.dumps(meta, ensure_ascii=False), node_id),
                )
            return True
        except Exception as exc:
            logger.error("FTS5 update error for %s: %s", node_id, exc)
            return False

    def close(self) -> None:
        self.conn.close()
