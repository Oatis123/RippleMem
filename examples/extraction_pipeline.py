"""Example of using FactExtractor and EventExtractor (including custom prompts)."""

from ripplemem import EventExtractor, FactExtractor, LLMConfig, RippleMem, RippleMemConfig

# Configure embeddings and extractor LLM (or leave empty to auto-load from env vars)
mem_config = RippleMemConfig(
    data_dir="./demo_memory",
    embedding_provider="openrouter",
    embedding_model="openai/text-embedding-3-small",
)
llm_config = LLMConfig(
    provider="openrouter",
    model="google/gemma-3-27b-it",
)

messages = [
    {"role": "user", "content": "I switched from Linux to Windows 11 on my main workstation."},
    {"role": "assistant", "content": "Got it! Still using Python and FastAPI on it?"},
    {"role": "user", "content": "Yep, Python for backend and a bit of Kotlin for mobile."},
]

with RippleMem(config=mem_config) as mem:
    # 1. Extract and reconcile static long-term facts (ADD / UPDATE / DELETE / NOOP)
    fact_extractor = FactExtractor(
        memory=mem,
        llm_config=llm_config,
        user_name="Alice",
        assistant_name="Nova",
        # Optional: override prompts completely for your own domain/persona
        # extractor_prompt="...",
        # reconciler_prompt="...",
    )
    fact_results = fact_extractor.extract(messages)
    print("Fact reconciliation results:", fact_results)

    # 2. Archive the conversation window as a dense episodic event snapshot
    event_extractor = EventExtractor(
        memory=mem,
        llm_config=llm_config,
        user_name="Alice",
        assistant_name="Nova",
    )
    event_id = event_extractor.extract(messages)
    print("Saved event ID:", event_id)
