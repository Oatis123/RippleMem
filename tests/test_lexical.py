"""Unit tests for SQLite FTS5 LexicalMemory."""

from __future__ import annotations

from pathlib import Path

from ripplemem.lexical import LexicalMemory


def test_lexical_remember_finds_keyword_overlap_en_and_ru(tmp_path: Path) -> None:
    lex = LexicalMemory(tmp_path / "lexical.db", threshold=0.3)
    try:
        assert lex.remember("n1", "Alice writes FastAPI backend services in Python") == []
        matches = lex.remember("n2", "Alice builds Python FastAPI APIs")
        assert any(node_id == "n1" for node_id, _ in matches)

        assert lex.remember("n3", "Пользователь любит зеленый чай и улун") == []
        ru_matches = lex.remember("n4", "Пользователь заваривает зеленый чай")
        assert any(node_id == "n3" for node_id, _ in ru_matches)
    finally:
        lex.close()


def test_lexical_handles_fts5_reserved_words_and_delete(tmp_path: Path) -> None:
    lex = LexicalMemory(tmp_path / "lexical.db")
    try:
        # Must not raise FTS5 syntax errors when text contains NEAR / NOT / OR / AND.
        lex.remember("n1", "Coffee shop NEAR station NOT open OR closed AND empty")
        assert lex.update("n1", "Coffee shop near central station") is True
        assert lex.delete("n1") is True
    finally:
        lex.close()
