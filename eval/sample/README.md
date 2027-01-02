# Sample evaluation dataset (NCERT / JEE-style)

This folder is a **small, labelled sample set** for smoke-testing the retrieval harness without a GPU, Supabase project, or Sarvam API key.

It is **not** a substitute for a full-corpus evaluation. Numbers computed from this set must be labelled as sample-set results.

## Contents

| File | Role |
| --- | --- |
| `corpus.jsonl` | 24 original textbook-style passages covering Class 11–12 Physics, Chemistry, and Maths. Wording is original educational paraphrase, not copied NCERT pages. |
| `qa.jsonl` | 16 questions with grade/subject filters, graded relevance judgements, gold citation ids, and short gold answers. |

## QA schema

Each line of `qa.jsonl` is one JSON object:

```json
{
  "id": "q01",
  "question": "According to Newton's second law, how is net force related to mass and acceleration?",
  "grade": 11,
  "subject": "Physics",
  "curriculum": "CBSE",
  "relevant": {"p11-newton2": 3, "p11-newton3": 1},
  "gold_citations": ["p11-newton2"],
  "gold_answer": "Net force equals mass times acceleration, F = ma, for constant mass."
}
```

- `relevant` maps chunk id → graded relevance (`3` = highly relevant, `1` = marginally relevant).
- `gold_citations` are the chunk ids an answer should cite.
- Filters (`grade`, `subject`) match the production retrieval contract.

## Run

From the repository root:

```bash
python run_eval.py --dataset sample --backend sample --embedder hashed-offline
```

To score the same sample questions with BGE-M3 (requires the local checkpoint or `RAG_SIDECAR_URL`):

```bash
python run_eval.py --dataset sample --backend sample --embedder bge-m3
```
