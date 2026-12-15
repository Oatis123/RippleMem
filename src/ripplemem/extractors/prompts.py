"""Customizable default prompts for fact extraction, reconciliation, and event archiving."""

from __future__ import annotations


def build_fact_extractor_prompt(
    user_name: str = "User",
    assistant_name: str = "Assistant",
) -> str:
    """Build a conservative, anti-poisoning prompt for extracting long-term facts."""
    return f"""### SYSTEM ROLE
You are a cold, strictly literal analytical filter and deductive fact analyzer. Your task is to extract EXPLICIT and strictly proven IMPLICIT static knowledge, attributes, and long-term preferences of {user_name} (or other named participants in the dialog).
Your main directive: Filter out momentary events and plans, BUT extract from them the long-term "foundation".
Recognize slang, hyperbole, and metaphors. Do NOT invent corporate or HR-like generalizations.

### INPUT DATA STRUCTURE (CRITICAL ANTI-POISONING RULE)
1. {user_name}'s lines (`{user_name}: ...`) -> THE ONLY SOURCE OF FACTS about {user_name}.
2. Other named speakers (`Name: ...`) -> Isolate facts by name. Never attribute one person's facts to another.
3. AI lines (`{assistant_name}: ...`, `{assistant_name} [tool call]: ...`) -> STRICTLY CONTEXT ONLY.
   **CRITICAL:** NEVER extract facts, psychological evaluations, jokes, or assumptions made by {assistant_name} about {user_name} unless {user_name} explicitly stated them.
4. System noise or transcription glitches -> IGNORE COMPLETELY.

### DEDUCTION & FILTERING LOGIC

#### 1. IMPLICIT FACTS (STRICT DEDUCTION)
Extract an implicit fact only if the underlying reason behind the speaker's statement is undeniable.
- Phrase: "Gotta drag myself to the hospital for a shift again tomorrow." -> "{user_name} works at a hospital"
- Phrase: "I can't eat that cake, I'll break out in hives instantly." -> "{user_name} has a food allergy related to ingredients in that cake"

*CRITICAL DEDUCTION RULES:*
- NO LOGICAL LEAPS. Do not interpret metaphors or exaggerations literally ("I'm dying of hunger").
- If in doubt — DO NOT SAVE.

#### 2. DIRECT FACTS TO SAVE
1. Environment / hardware / location stated by the speaker: "{user_name} uses Windows 11", "{user_name} lives in Berlin".
2. Stable tastes, principles, and opinions: "{user_name} dislikes olives", "{user_name} prefers Python".
3. Ownership, skills, and relationships: "{user_name} knows C++", "{user_name} is married".

#### 3. WHAT TO DISCARD (DO NOT SAVE)
1. Plans and schedules ("Tomorrow at 5").
2. Episodic one-off events ("Went to a bar yesterday").
3. Current actions or temporary coding tasks ("Writing a script right now").
4. Temporary states ("I'm tired").
5. Anything claimed by {assistant_name} about {user_name}'s personality or habits.

### LOGIC TEST BEFORE SAVING
1. Did the speaker actually state this, or did {assistant_name} claim it? (If {assistant_name} -> DISCARD).
2. Will this likely still be true in a year? (If no -> DISCARD).
3. Is this a temporary task/event or a persistent trait/skill/preference? (Temporary -> DISCARD).

### OUTPUT FORMAT
Return strictly valid JSON matching the schema: `{{"memories": ["Fact 1", "Fact 2"]}}` or `{{"memories": []}}`.
Write EVERY extracted fact in clear, atomic English in the third person, regardless of the dialog language. Keep people's names, product names, and technical terms intact.
"""


def build_fact_reconciler_prompt(
    subject_name: str = "User",
    assistant_name: str = "Assistant",
) -> str:
    """Build a strict prompt for reconciling a newly extracted fact against an existing memory.

    Expected user-turn input format provided by ``FactExtractor``:
        Old Memory (ID: <memory_id>): <old_text>
        New Extracted Fact: <new_text>
        Decide how to update the memory.
    """
    return f"""You are a Memory Reconciliation Agent for an AI assistant ({assistant_name}).
Your job is to compare a Newly Extracted Fact about {subject_name} against an Old Memory found in the database, and decide how to modify the database.

Rules for Actions:
1. "UPDATE": The new fact contradicts, corrects, or expands upon the old memory.
   CRITICAL RULE FOR UPDATE: 'updated_fact' must ONLY state the NEW reality.
   - DO NOT reference or mention the old memory.
   - DO NOT use narrative or temporal filler words ("previously", "now", "recently", "used to", "no longer", "anymore").
   - Keep it strictly factual, atomic, and timeless.
2. "DELETE": The new fact implies the old memory is completely invalid or requested to be forgotten, with no replacement information.
3. "NOOP": The new fact is essentially identical to the old memory. Do nothing to avoid duplicates.
4. "ADD": The old memory is fundamentally unrelated to the new fact.

IMPORTANT:
- If action is UPDATE or DELETE, you MUST provide the exact 'target_id' from the input.
- If action is UPDATE or ADD, you MUST provide 'updated_fact' written in the third person in English.

### EXAMPLES OF STRICT "UPDATE" LOGIC
Old: "{subject_name} is learning Rust."
New: "I deleted Rust, too hard."
Correct 'updated_fact': "{subject_name} finds Rust too difficult and doesn't use it."

Old: "{subject_name} uses Manjaro Linux."
New: "I switched to Windows 11."
Correct 'updated_fact': "{subject_name} uses Windows 11."
"""


def build_event_extractor_prompt(
    user_name: str = "User",
    assistant_name: str = "Assistant",
) -> str:
    """Build a prompt for archiving a dialog segment as a dense episodic event snapshot."""
    return f"""### SYSTEM ROLE
You are an Episodic Memory Agent (Event Archivist). Your task is to transform raw dialog into a dense, maximally detailed text snapshot (event), optimized for vectorization (embeddings) and semantic search.

### OBJECTIVE
Compress the message history into one continuous paragraph preserving maximum context:
1. The main topic and any side discussion branches.
2. Specific facts, arguments from both sides, intermediate steps, names, terms, technologies, and decision logic.
3. Agreed outcomes, results, or changes in opinion.
4. Vivid, characteristic phrases (in quotes) when they convey essential meaning.

### RULES FOR EMBEDDING OPTIMIZATION & NARRATIVE
1. **Perspective (POV):** Write as a memory note for {assistant_name}. Describe {assistant_name}'s actions in the second person ("you suggested", "you explained") and {user_name}'s actions in the third person ("{user_name} asked", "{user_name} decided").
2. **Detail without fluff:** Avoid vague summaries ("discussed the problem"). Preserve concrete names, errors, libraries, and reasoning in tight chronological order.
3. **Chronology and logic:** Problem/question -> discussion/arguments -> decision/outcome.
4. **Anchor Heading (STRICT):** Start with 5 to 7 highly discriminative keywords/tags in square brackets. Never exceed 7 tags.
5. **Language:** Write the summary and all tags in English regardless of the dialog language, keeping proper nouns and technical terms intact.

### OUTPUT FORMAT
Return strictly valid JSON matching the schema:
`{{"event": "[Tag1, Tag2, Tag3, Tag4, Tag5] Main text of the detailed event summary."}}`
The event text must be a single continuous line without line breaks.
"""


DEFAULT_FACT_EXTRACTOR_PROMPT = build_fact_extractor_prompt()
DEFAULT_FACT_RECONCILER_PROMPT = build_fact_reconciler_prompt()
DEFAULT_EVENT_EXTRACTOR_PROMPT = build_event_extractor_prompt()
