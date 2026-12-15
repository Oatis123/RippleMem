"""Fact extraction and ADD/UPDATE/DELETE/NOOP memory reconciliation pipeline."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..config import LLMConfig, UsageCallback
from ..manager import RippleMem
from ._llm import OpenAIStructuredLLM, StructuredLLMClient, format_dialog
from .prompts import build_fact_extractor_prompt, build_fact_reconciler_prompt

logger = logging.getLogger("ripplemem.extractors.facts")


class FactExtractionSchema(BaseModel):
    """Structured output schema for extracted long-term facts."""

    memories: list[str] = Field(
        default_factory=list,
        description="List of new important long-term facts, conditions, or preferences extracted from the dialog.",
    )


class MemoryReconciliationSchema(BaseModel):
    """Structured output schema for reconciling a new fact against an existing memory."""

    action: Literal["ADD", "UPDATE", "DELETE", "NOOP"] = Field(
        description=(
            "ADD: totally new fact. UPDATE: replaces or refines the old fact. "
            "DELETE: contradicts and removes the old fact. NOOP: duplicate."
        )
    )
    target_id: str | None = Field(
        default=None,
        description="The ID of the existing memory to update or delete. Null if action is ADD.",
    )
    updated_fact: str | None = Field(
        default=None,
        description="The finalized text of the fact to store. Required for ADD and UPDATE.",
    )


@dataclass(frozen=True)
class ReconciliationResult:
    """Summary of how an extracted fact was applied to RippleMem."""

    action: Literal["ADD", "UPDATE", "DELETE", "NOOP"]
    fact: str
    target_id: str | None = None
    saved_id: str | None = None


class FactExtractor:
    """Extracts static long-term facts from a dialog and reconciles conflicts in RippleMem.

    Supports both out-of-the-box default prompts (parameterized by ``user_name`` and
    ``assistant_name``) and fully custom ``extractor_prompt`` / ``reconciler_prompt``.
    """

    def __init__(
        self,
        memory: RippleMem,
        llm_config: LLMConfig | None = None,
        *,
        extractor_prompt: str | None = None,
        reconciler_prompt: str | None = None,
        user_name: str = "User",
        assistant_name: str = "Assistant",
        similarity_threshold: float = 0.65,
        memory_type: str = "fact",
        llm_client: StructuredLLMClient | None = None,
        on_usage: UsageCallback | None = None,
        stats_role: str = "fact_extraction",
    ) -> None:
        self.memory = memory
        self.user_name = user_name
        self.assistant_name = assistant_name
        self.similarity_threshold = similarity_threshold
        self.memory_type = memory_type
        self.stats_role = stats_role

        self.extractor_prompt = (
            extractor_prompt
            if extractor_prompt is not None
            else build_fact_extractor_prompt(user_name=user_name, assistant_name=assistant_name)
        )
        self.reconciler_prompt = (
            reconciler_prompt
            if reconciler_prompt is not None
            else build_fact_reconciler_prompt(
                subject_name=user_name,
                assistant_name=assistant_name,
            )
        )

        if llm_client is not None:
            self.llm: StructuredLLMClient = llm_client
        else:
            cfg = llm_config if llm_config is not None else LLMConfig()
            self.llm = OpenAIStructuredLLM(cfg, on_usage=on_usage or memory.config.on_usage)

    def extract(self, messages: Sequence[Any]) -> list[ReconciliationResult]:
        """Extract facts from ``messages`` and reconcile each candidate with ``self.memory``."""
        transcript = format_dialog(
            messages,
            user_name=self.user_name,
            assistant_name=self.assistant_name,
        )
        if not transcript:
            logger.debug("Empty dialog transcript; skipping fact extraction.")
            return []

        try:
            extraction = self.llm.invoke_structured(
                system_prompt=self.extractor_prompt,
                user_content=transcript,
                schema=FactExtractionSchema,
                operation=self.stats_role,
                purpose="extract_facts",
            )
        except Exception as exc:
            logger.error("Fact extraction LLM call failed: %s", exc)
            return []

        facts = [f.strip() for f in (extraction.memories or []) if f and f.strip()]
        if not facts:
            logger.info("No facts extracted from dialog.")
            return []

        results: list[ReconciliationResult] = []
        for new_fact in facts:
            try:
                closest = self.memory.v_memory.find_closest(new_fact, is_query=True)

                if closest is not None and closest[2] >= self.similarity_threshold:
                    old_id, old_doc, best_sim = closest
                    logger.debug(
                        "Found related memory (%.2f): %r (ID: %s) for new fact: %r",
                        best_sim,
                        old_doc,
                        old_id,
                        new_fact,
                    )
                    reconciliation_input = (
                        f"Old Memory (ID: {old_id}): {old_doc}\n"
                        f"New Extracted Fact: {new_fact}\n"
                        "Decide how to update the memory."
                    )
                    decision = self.llm.invoke_structured(
                        system_prompt=self.reconciler_prompt,
                        user_content=reconciliation_input,
                        schema=MemoryReconciliationSchema,
                        operation="fact_reconciliation",
                        purpose=self.stats_role,
                    )
                    logger.info(
                        "Reconciliation decision: %s on target %s",
                        decision.action,
                        decision.target_id,
                    )

                    if decision.action == "ADD":
                        text_to_save = decision.updated_fact or new_fact
                        saved_id = self.memory.remember(text=text_to_save, type=self.memory_type)
                        results.append(
                            ReconciliationResult(
                                action="ADD",
                                fact=text_to_save,
                                saved_id=saved_id,
                            )
                        )
                    elif decision.action == "UPDATE" and decision.target_id:
                        if decision.updated_fact:
                            self.memory.update(
                                memory_id=decision.target_id,
                                new_text=decision.updated_fact,
                                type=self.memory_type,
                            )
                            results.append(
                                ReconciliationResult(
                                    action="UPDATE",
                                    fact=decision.updated_fact,
                                    target_id=decision.target_id,
                                    saved_id=decision.target_id,
                                )
                            )
                        else:
                            logger.warning(
                                "Reconciler chose UPDATE for %s without updated_fact; skipped.",
                                decision.target_id,
                            )
                            results.append(
                                ReconciliationResult(
                                    action="NOOP",
                                    fact=new_fact,
                                    target_id=decision.target_id,
                                )
                            )
                    elif decision.action == "DELETE" and decision.target_id:
                        self.memory.delete(memory_id=decision.target_id)
                        results.append(
                            ReconciliationResult(
                                action="DELETE",
                                fact=new_fact,
                                target_id=decision.target_id,
                            )
                        )
                    else:
                        results.append(
                            ReconciliationResult(
                                action="NOOP",
                                fact=new_fact,
                                target_id=decision.target_id or old_id,
                            )
                        )
                else:
                    saved_id = self.memory.remember(text=new_fact, type=self.memory_type)
                    results.append(
                        ReconciliationResult(
                            action="ADD",
                            fact=new_fact,
                            saved_id=saved_id,
                        )
                    )
            except Exception as exc:
                logger.error("Error processing extracted fact %r: %s", new_fact, exc)
                continue

        return results
