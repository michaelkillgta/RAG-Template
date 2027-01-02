# TestBee RAG Template — Full Architecture

## Pipeline Overview

```
PDFs
 └── data/raw_pdfs/<curriculum>/<classXX>/<subject>/<file>.pdf
          │
          ▼
┌─────────────────────────────────────────────────────┐
│                  INGESTION PIPELINE                 │
│                  run_ingest.py                      │
│                                                     │
│  1. src/ingest.py                                   │
│     ├── Docling DocumentConverter  → parse PDF      │
│     ├── HybridChunker (512 tokens) → split text     │
│     └── inject_metadata()         → attach tags     │
│         (curriculum, grade, subject, chapter, page) │
│                                                     │
│  2. src/embed.py                                    │
│     └── BGE-M3 (local GPU/CPU)    → 1024-dim vector │
│         loaded from data/models/bge-m3/             │
│                                                     │
│  3a. src/retrieve.py (ChromaDB — local)             │
│      └── PersistentClient → upsert chunks+vectors   │
│                                                     │
│  3b. src/supabase_migrate.py (Supabase — cloud)     │
│      └── pgvector table: textbook_chunks            │
└─────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────┐
│                  VECTOR STORES                      │
│                                                     │
│  Local:  ChromaDB  (data/vector_store/)             │
│  Cloud:  Supabase  (pgvector + match_chunks fn)     │
└─────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────┐
│                  QUERY / BOT LAYER                  │
│                                                     │
│  src/telegram_bot.py                                │
│     │                                               │
│     ├── /setgrade 11|12                             │
│     ├── /setsubject Physics|Chemistry|Maths         │
│     │                                               │
│     ├── src/retrieve.py       ← ChromaDB query      │
│     │   (cosine distance ≤ 0.55)                    │
│     │                                               │
│     ├── src/supabase_retrieve.py ← Supabase query   │
│     │   (cosine similarity ≥ 0.45)                  │
│     │                                               │
│     └── src/generate.py                             │
│         ├── filter top-6 relevant chunks            │
│         ├── build_prompt() → context + question     │
│         └── call_sarvam_api() → sarvam-m model      │
│                                                     │
│  src/latex_formatter.py                             │
│     └── formats math formulas in bot replies        │
└─────────────────────────────────────────────────────┘
```

---

## Key Components

| File | Role |
|------|------|
| `src/config.py` | All paths, env vars, `DocumentMetadata` Pydantic schema, `Curriculum` enum |
| `src/ingest.py` | PDF → Docling → HybridChunker → tagged chunks |
| `src/embed.py` | BGE-M3 local embedding model (GPU fp16) |
| `src/retrieve.py` | ChromaDB read/write |
| `src/supabase_migrate.py` | Upload chunks to Supabase pgvector |
| `src/supabase_retrieve.py` | Query Supabase `match_chunks` function |
| `src/generate.py` | Build prompt + call Sarvam AI API |
| `src/telegram_bot.py` | Telegram interface, session state, logging |
| `src/latex_formatter.py` | Math formula rendering for bot output |
| `src/retrieval/` | Dense BGE-M3, BM25, hybrid RRF, and reranking |
| `src/eval/` | recall@k, nDCG@k, citation faithfulness |
| `run_eval.py` | Evaluation CLI for sample and full datasets |
| `mcp_server.py` | MCP tools: `search_textbook`, `answer_with_citations` |

---

## Data Flow (single user query)

```
User asks question on Telegram
        ↓
telegram_bot.py applies grade+subject filter
        ↓
Embed question with BGE-M3
        ↓
Query ChromaDB or Supabase with embedding + metadata filter
        ↓
Top-6 relevant chunks returned
        ↓
generate.py builds prompt (curriculum-aware preamble + chunks + question)
        ↓
Sarvam AI (sarvam-m model) generates answer
        ↓
latex_formatter.py renders formulas
        ↓
Reply sent to user
```

---

## Two Backend Options

| | ChromaDB | Supabase |
|--|----------|----------|
| Type | Local file | Cloud (pgvector) |
| Setup | Auto, no config | Needs `SUPABASE_URL` + keys in `.env` |
| SQL setup | None | Run `supabase_setup.sql` once |
| Score | Cosine distance (lower = better) | Cosine similarity (higher = better) |
