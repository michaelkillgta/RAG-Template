# TestBee RAG - Complexity and Embedding Document

This document explains in beginner English:
- how tough this project is,
- how text is converted to embeddings using Docling + BGE-M3,
- what can go wrong, and
- how to run it correctly.

---

## 1) How complex is TestBee RAG?

Short answer: **Medium to High**.

Why it feels hard:
- Many parts work together: ingest, embeddings, vector DB, prompt, bot.
- If one part is wrong (subject, grade, folder path, key), final answer can be wrong.
- There are two scoring styles in history (Chroma vs Supabase), so docs must stay aligned.

| Area | Difficulty | Reason |
| --- | --- | --- |
| PDF parsing | Medium | Real textbooks have noisy layouts |
| Chunking | Medium | Wrong chunk size hurts retrieval quality |
| Embedding | Medium-High | Model + GPU/runtime setup needed |
| Vector retrieval | Medium | Metadata filters + score interpretation |
| Bot behavior | Medium | Session settings must match ingested data |
| Prompt safety | High | Prompt injection and weak context handling |

---

## 2) End-to-end pipeline (simple flow)

```text
PDF -> Docling parser -> Chunker -> Metadata injection -> BGE-M3 embeddings
-> Supabase textbook_chunks

User question -> Question embedding -> Supabase match_chunks
-> generate.py prompt -> Sarvam response -> Telegram bot reply
```

---

## 3) How text becomes embeddings (Docling + BGE-M3)

### Step A: Parse PDF with Docling
File: `src/ingest.py`
- `initialize_converter()` creates converter.
- `convert_pdf()` turns PDF into structured Docling document.

### Step B: Chunk text
File: `src/ingest.py`
- `chunk_document()` uses `HybridChunker` with tokenizer from BGE-M3 path.
- `max_tokens=512`, `merge_peers=True`.

### Step C: Attach metadata
File: `src/ingest.py`
- Adds curriculum, grade, subject, chapter, page, section heading.
- This metadata is critical for filtered retrieval later.

### Step D: Create embeddings
File: `src/embed.py`
- `load_model()` loads local BGE-M3 (`data/models/bge-m3`), prefers CUDA.
- `embed_chunks()` encodes chunk text into vectors (`normalize_embeddings=True`).

### Step E: Store vectors
File: `run_ingest.py`
- Stores `text + embedding + metadata` into Supabase `textbook_chunks`.

### Step F: Retrieve for user query
File: `src/supabase_retrieve.py`
- Calls RPC `match_chunks` with filters (grade + subject).
- Returns top relevant chunks by similarity.

---

## 4) Why wrong answers can happen

| Problem | Common root cause |
| --- | --- |
| Physics question returns Chemistry passages | `/setsubject` mismatch or bad ingested metadata |
| \"No info in passages\" type answer | Retrieval weak/off-topic + strict prompt |
| Class 11 subject count is zero | Data not ingested for that filter or naming mismatch |
| Code changed but behavior same | Bot process not restarted |

---

## 5) What was improved in this setup

- Added ingest controls:
  - `python run_ingest.py --all` (full corpus, no subject restriction)
  - `python run_ingest.py --subject maths` (single subject)
- Improved `src/generate.py`:
  - context budgeting for stability,
  - safer prompt behavior,
  - strips `<think>...</think>`.
- Improved `src/telegram_bot.py`:
  - no raw exception leak to users,
  - request length guard,
  - structured latency and request logs.
- Updated docs and agent workflow:
  - `README.md`, `AGENTS.md`, Cursor rule bridge.

---

## 6) Run checklist (beginner)

1. Put PDFs in required path:
   - `data/raw_pdfs/<curriculum>/<classXX>/<subject>/<file>.pdf`
2. Ensure `.env` has required keys:
   - `SUPABASE_URL`, `SUPABASE_KEY`, `SUPABASE_SERVICE_KEY`, `SARVAM_API_KEY`, `TELEGRAM_BOT_TOKEN`
3. Run ingest:
   - full: `python run_ingest.py --all`
4. Verify SQL counts:
   - total chunks for class,
   - subject breakdown.
5. Start bot:
   - `python src/telegram_bot.py`
6. In Telegram:
   - `/start`
   - `/setgrade ...`
   - `/setsubject ...`

---

## 7) Final beginner summary

TestBee RAG is not a small script; it is a full pipeline.
The project works best when these three things are correct:
1) metadata,
2) session filters,
3) retrieval/prompt behavior.

If those are correct, Docling + BGE-M3 + Supabase gives strong answers.
