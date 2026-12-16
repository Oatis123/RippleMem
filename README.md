# RippleMem

Associative long-term memory for AI agents, built on ChromaDB, SQLite FTS5, and a weighted SQLite WAL graph.

Plain top-k vector search tends to pull isolated chunks that happen to match the query wording. RippleMem takes a different route: on write, each memory is linked to existing ones by both semantic similarity and lexical overlap; on recall, it finds the closest vector match and walks outward through weighted graph edges (1-hop for normal links, 2-hop through strong level-3 links) to pull related context along with it.

![Associative ripple recall in RippleMem](docs/assets/ripple-recall.png)

## Architecture

Each memory is stored across three local files inside `data_dir`:

![RippleMem write, reconciliation and storage pipeline](docs/assets/architecture.png)

- `db/` (ChromaDB) handles semantic lookup and deduplication for `fact` nodes (`cosine > 0.95`).
- `lexical.db` (SQLite FTS5, WAL mode) catches exact terms, names, and entities via BM25 + Dice similarity (EN/RU stop words included).
- `graph.db` (SQLite WAL) holds nodes (`fact` or `event`) and undirected weighted edges with indexed 1-hop / 2-hop traversal and `ON DELETE CASCADE` edge pruning. Existing `graph.json` files from v0.1.x are auto-migrated on first startup (`graph.json.migrated`); corrupt files are quarantined to `*.corrupt-*` instead of being overwritten.

## Install

```bash
pip install ripplemem              # core: chromadb + sqlite fts5 + graph
pip install "ripplemem[openai]"    # OpenRouter, OpenAI, or any OpenAI-compatible API
pip install "ripplemem[ollama]"    # local Ollama embeddings
pip install "ripplemem[all]"       # all providers and extractors
```

From source:

```bash
git clone https://github.com/Oatis123/RippleMem.git
cd RippleMem
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -e ".[all,dev]"
```

## Quickstart

By default `RippleMem()` reads provider settings from environment variables (see `.env.example`):

```bash
export OPENROUTER_API_KEY="sk-or-..."
export RIPPLEMEM_DATA_DIR="./memory_data"
```

```python
from ripplemem import RippleMem

with RippleMem() as mem:
    mem.remember("Alex builds backend services in Python and FastAPI", type="fact")
    mem.remember("Alex uses SQLite WAL for lightweight local state", type="fact")

    recalled = mem.recall("What stack does Alex use for local state?", top_k=5)
    print(recalled)
```

Or pass `RippleMemConfig` explicitly. Explicit arguments override env vars, and env vars override defaults.

```python
from ripplemem import RippleMem, RippleMemConfig

# Cloud (OpenRouter / OpenAI / custom OpenAI-compatible base_url)
cfg = RippleMemConfig(
    data_dir="./memory_data",
    embedding_provider="openrouter",
    embedding_model="openai/text-embedding-3-small",
    embedding_api_key="sk-or-...",
)

# Local (Ollama)
local_cfg = RippleMemConfig(
    data_dir="./memory_data",
    embedding_provider="ollama",
    embedding_model="embeddinggemma:300m",
    ollama_host="http://localhost:11434",
)

mem = RippleMem(config=local_cfg)
```

## Fact and Event Extractors

RippleMem includes two optional LLM extractors built on the `openai` SDK and Pydantic structured outputs (no LangChain required; works with OpenRouter, OpenAI, and Ollama's `/v1` endpoint):

- `FactExtractor` pulls durable facts from a dialog and reconciles each one against the nearest existing memory (`ADD`, `UPDATE`, `DELETE`, `NOOP`).
- `EventExtractor` compresses a dialog window into a single dense episodic memory (`type="event"`).

```python
from ripplemem import EventExtractor, FactExtractor, LLMConfig, RippleMem

mem = RippleMem()
llm = LLMConfig(provider="openrouter", model="google/gemma-3-27b-it")

facts = FactExtractor(memory=mem, llm_config=llm, user_name="Alex", assistant_name="Bot")
events = EventExtractor(memory=mem, llm_config=llm, user_name="Alex", assistant_name="Bot")

dialog = [
    {"role": "user", "content": "Switched my desktop to Windows 11. Still hate olives."},
    {"role": "assistant", "content": "Got it."},
]

fact_results = facts.extract(dialog)
event_id = events.extract(dialog)
```

### Custom prompts

You can replace the default prompts while keeping Pydantic output parsing enforced:

```python
facts = FactExtractor(
    memory=mem,
    llm_config=llm,
    extractor_prompt=my_extractor_prompt,
    reconciler_prompt=my_reconciler_prompt,
)
```

When writing a custom `reconciler_prompt`, expect this user message format:

```text
Old Memory (ID: <memory_id>): <old_text>
New Extracted Fact: <new_text>
Decide how to update the memory.
```

Messages can be standard OpenAI dicts (`{"role": "user", "content": "..."}`) or any duck-typed message object with `.type` / `.role` and `.content` (including LangChain messages).

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `RIPPLEMEM_DATA_DIR` | Storage directory (`db/`, `lexical.db`, `graph.db`) | `./ripplemem_data` |
| `RIPPLEMEM_EMBEDDING_PROVIDER` | `ollama`, `openrouter`, `openai`, `openai_compatible` | Auto from API keys, else `ollama` |
| `RIPPLEMEM_EMBEDDING_MODEL` | Embedding model name | Provider default |
| `RIPPLEMEM_EMBEDDING_BASE_URL` | Custom OpenAI-compatible URL | Provider default |
| `RIPPLEMEM_EMBEDDING_API_KEY` | Embedding key (falls back to `RIPPLEMEM_API_KEY` / provider key) | - |
| `RIPPLEMEM_OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `RIPPLEMEM_OLLAMA_WARMUP_STEPS` | Warmup requests on Ollama init | `0` |
| `RIPPLEMEM_LLM_PROVIDER` | Extractor LLM provider | Auto from API keys, else `ollama` |
| `RIPPLEMEM_LLM_MODEL` | Extractor LLM model | Provider default |
| `RIPPLEMEM_LLM_BASE_URL` | Custom LLM base URL | Provider default |
| `RIPPLEMEM_LLM_API_KEY` | LLM key (falls back to `RIPPLEMEM_API_KEY` / provider key) | - |

## Telemetry Hook and Custom Embedders

Pass `on_usage` to `RippleMemConfig` or `LLMConfig` to receive `UsageEvent` records (model, tokens, cost, latency):

```python
from ripplemem import RippleMem, RippleMemConfig, UsageEvent

def track(event: UsageEvent) -> None:
    print(event.operation, event.model, event.input_tokens, event.cost_usd)

mem = RippleMem(config=RippleMemConfig(on_usage=track))
```

To use another embedding backend (e.g. `sentence-transformers`), pass any object implementing the `Embedder` protocol (`model_name`, `collection_key`, `embed_passage`, `embed_query`, `embed_passages`) to `RippleMem(embedder=...)`.

## Performance

Local storage and traversal overhead measured on ChromaDB + SQLite FTS5 + SQLite WAL `graph.db` with a zero-network local embedder (excludes cloud embedding / LLM API latency):

![RippleMem local recall and remember latency benchmark](docs/assets/benchmark.png)

| Stored nodes | `recall(top_k=10)` p50 / p95 | `remember()` SQLite WAL p50 / p95 | `remember()` v0.1 `graph.json` p50 / p95 | 2-hop graph walk p50 |
|---:|---:|---:|---:|---:|
| 100 | 1.17 ms / 1.61 ms | 12.2 ms / 13.1 ms | 16.8 ms / 20 ms | 0.020 ms |
| 500 | 1.28 ms / 1.59 ms | 15.2 ms / 16.7 ms | 26.6 ms / 47 ms | 0.018 ms |
| 1,000 | 1.58 ms / 1.97 ms | 19.5 ms / 40.7 ms | 35.6 ms / 58 ms | 0.024 ms |
| 5,000 | 2.04 ms / 2.49 ms | 24.5 ms / 43.4 ms | 124.5 ms / 158 ms | 0.025 ms |

Switching from full-file `graph.json` rewrites to SQLite WAL cuts `remember()` median latency by **5.1x** at 5,000 nodes (24.5 ms vs 124.5 ms; p95 43.4 ms vs 158 ms), while keeping the indexed 2-hop SQL graph walk around **~0.025 ms**.

## CLI

```bash
ripplemem --data-dir ./memory_data list --limit 20
ripplemem --data-dir ./memory_data search "fastapi"
ripplemem --data-dir ./memory_data inspect <memory_id>
ripplemem --data-dir ./memory_data delete <memory_id> --dry-run
ripplemem --data-dir ./memory_data reindex --provider openrouter --model openai/text-embedding-3-large
```

## Development

```bash
pytest
ruff check src tests examples
```

Tests run offline using local test doubles.

## License

MIT. See [LICENSE](LICENSE).
