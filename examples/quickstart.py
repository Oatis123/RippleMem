"""Minimal RippleMem quickstart using environment variables or explicit config."""

from ripplemem import RippleMem, RippleMemConfig

# Option A: Load provider, model, and API key automatically from environment variables:
#   export OPENROUTER_API_KEY="sk-or-..."
#   export RIPPLEMEM_DATA_DIR="./my_memory"
# mem = RippleMem()

# Option B: Explicit configuration (cloud or local Ollama)
config = RippleMemConfig(
    data_dir="./demo_memory",
    embedding_provider="ollama",  # or "openrouter" / "openai" / "openai_compatible"
    embedding_model="embeddinggemma:300m",
)

with RippleMem(config=config) as mem:
    fact_id = mem.remember("Alice prefers Python and FastAPI for backend APIs", type="fact")
    mem.remember("Alice uses SQLite for lightweight local tools", type="fact")
    mem.remember(
        "[FastAPI, SQLite, prototype] Alice asked you to scaffold a local service.",
        type="event",
    )

    recalled = mem.recall("What stack does Alice use for backend services?", top_k=5)
    for item in recalled:
        print("-", item)

    if fact_id:
        mem.update(fact_id, "Alice prefers Python, FastAPI, and PostgreSQL for backend APIs")
