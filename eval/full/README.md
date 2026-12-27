# Full-dataset evaluation

Use this path after textbooks are ingested into ChromaDB or Supabase. Full-run scores belong in the README results table only after you actually run the harness on that index. Until then the README keeps clearly marked placeholders.

## 1. Build a QA file

Create `eval/full/qa.jsonl` with the same schema as `eval/sample/qa.jsonl`:

- `id`, `question`, `grade`, `subject`
- `relevant`: `{chunk_id: graded_relevance}`
- `gold_citations`: list of chunk ids
- optional `gold_answer` and `generated_answer`

Chunk ids must match the ids stored in your corpus dump or returned by the live retriever.

Aim for coverage across:

- Class 11 and 12
- Physics, Chemistry, and Maths
- CBSE, JEE Main, and JEE Advanced phrasing
- both keyword-style and paraphrased questions

## 2. Optional corpus dump (recommended for BM25)

Hybrid search on a live vector store currently BM25-scores the dense candidate pool. For a true corpus-wide BM25 + dense comparison, export chunks to `eval/full/corpus.jsonl`:

```json
{"id": "chunk-001", "text": "...", "metadata": {"grade_level": 11, "subject": "Physics", "chapter": "...", "page_number": 12, "source_file": "keph101.pdf"}}
```

When `corpus.jsonl` is present, `run_eval.py` evaluates against that in-memory corpus (still using the embedder you select).

## 3. Run

Offline / dumped corpus:

```bash
python run_eval.py \
  --dataset full \
  --qa eval/full/qa.jsonl \
  --corpus eval/full/corpus.jsonl \
  --embedder bge-m3 \
  --output eval/full/results.json
```

Live Supabase index (requires `.env` keys, BGE-M3, and ingested chunks):

```bash
python run_eval.py \
  --dataset full \
  --backend supabase \
  --embedder bge-m3 \
  --output eval/full/results.json
```

Live Chroma index:

```bash
python run_eval.py --dataset full --backend chroma --embedder bge-m3
```

## 4. Publish numbers

Copy the printed Recall@k, nDCG@k, and citation faithfulness table into the README **Full-run** rows. Leave the **Sample-set** rows unchanged unless the sample files themselves change.

Do not paste API keys, project URLs with secrets, or raw `.env` contents into the results file.
