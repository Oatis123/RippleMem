"""Offline tests for FactExtractor and EventExtractor (including custom prompts)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from conftest import FakeEmbedder, FakeStructuredLLM

from ripplemem import EventExtractor, FactExtractor, RippleMem
from ripplemem.extractors import (
    EventSchema,
    FactExtractionSchema,
    MemoryReconciliationSchema,
)


@dataclass
class _DuckMessage:
    type: str
    content: object


def test_fact_extractor_add_update_delete_and_custom_prompts(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    with RippleMem(data_dir=tmp_path, embedder=fake_embedder) as mem:
        # 1. Fresh ADD with custom prompts.
        llm_add = FakeStructuredLLM(
            [FactExtractionSchema(memories=["Alice uses Linux Mint"])]
        )
        extractor = FactExtractor(
            memory=mem,
            extractor_prompt="CUSTOM EXTRACTOR PROMPT",
            reconciler_prompt="CUSTOM RECONCILER PROMPT",
            user_name="Alice",
            assistant_name="Nova",
            similarity_threshold=0.4,
            llm_client=llm_add,
        )
        res_add = extractor.extract(
            [
                {"role": "user", "content": "I run Linux Mint on my laptop."},
                {"role": "assistant", "content": "Nice choice!"},
            ]
        )
        assert len(res_add) == 1
        assert res_add[0].action == "ADD"
        saved_id = res_add[0].saved_id
        assert saved_id is not None
        assert llm_add.calls[0]["system_prompt"] == "CUSTOM EXTRACTOR PROMPT"
        assert "Alice: I run Linux Mint on my laptop." in llm_add.calls[0]["user_content"]
        assert "Nova: Nice choice!" in llm_add.calls[0]["user_content"]

        # 2. Conflict -> UPDATE existing fact.
        llm_update = FakeStructuredLLM(
            [
                FactExtractionSchema(memories=["Alice switched to Arch Linux"]),
                MemoryReconciliationSchema(
                    action="UPDATE",
                    target_id=saved_id,
                    updated_fact="Alice uses Arch Linux",
                ),
            ]
        )
        extractor.llm = llm_update
        res_upd = extractor.extract([{"role": "user", "content": "Switched to Arch Linux!"}])
        assert len(res_upd) == 1
        assert res_upd[0].action == "UPDATE"
        assert mem.graph.find_node(saved_id) == "Alice uses Arch Linux"
        assert llm_update.calls[1]["system_prompt"] == "CUSTOM RECONCILER PROMPT"

        # 3. Conflict -> DELETE existing fact.
        llm_delete = FakeStructuredLLM(
            [
                FactExtractionSchema(memories=["Alice no longer uses Arch Linux"]),
                MemoryReconciliationSchema(action="DELETE", target_id=saved_id),
            ]
        )
        extractor.llm = llm_delete
        res_del = extractor.extract([{"role": "user", "content": "Forget I use Arch Linux."}])
        assert len(res_del) == 1
        assert res_del[0].action == "DELETE"
        assert saved_id not in mem.graph.nodes


def test_event_extractor_supports_duck_typed_and_multimodal_messages(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    with RippleMem(data_dir=tmp_path, embedder=fake_embedder) as mem:
        llm = FakeStructuredLLM(
            [
                EventSchema(
                    event="[Python, SQLite, FTS5, migration, architecture] "
                    "Alice asked you to review the RippleMem package layout."
                )
            ]
        )
        extractor = EventExtractor(
            memory=mem,
            extractor_prompt="CUSTOM EVENT PROMPT",
            user_name="Alice",
            assistant_name="Nova",
            llm_client=llm,
        )
        event_id = extractor.extract(
            [
                _DuckMessage(type="human", content=[{"type": "text", "text": "Review RippleMem?"}]),
                _DuckMessage(type="ai", content="Sure, let's check the layout."),
            ]
        )
        assert event_id is not None
        node = mem.graph.get_node(event_id)
        assert node is not None and node.type == "event"
        assert llm.calls[0]["system_prompt"] == "CUSTOM EVENT PROMPT"
        assert "Alice: Review RippleMem?" in llm.calls[0]["user_content"]
