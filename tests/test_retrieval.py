"""Offline tests for BM25, hybrid fusion, filters, and reranking."""

from retrieval.bm25 import BM25Index
from retrieval.embeddings import HashedEmbedder
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.memory_store import MemoryCorpus
from retrieval.pipeline import search_textbook
from retrieval.types import SearchHit, normalize_subject


def test_normalize_subject_aliases():
    assert normalize_subject("math") == "Maths"
    assert normalize_subject("PHYSICS") == "Physics"


def test_bm25_ranks_keyword_match_first():
    docs = [
        "Ohm's law relates voltage current and resistance.",
        "The mole concept uses Avogadro's number.",
        "Coulomb's law describes electrostatic force.",
    ]
    index = BM25Index(docs)
    ranked = index.rank("Ohm's law resistance", top_k=2)
    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]


def test_rrf_promotes_docs_that_appear_in_both_lists():
    dense = [
        SearchHit("a", "alpha", score=0.9),
        SearchHit("b", "beta", score=0.8),
    ]
    sparse = [
        SearchHit("b", "beta", score=4.0),
        SearchHit("c", "gamma", score=3.0),
    ]
    fused = reciprocal_rank_fusion([dense, sparse], top_k=3)
    assert fused[0].chunk_id == "b"


def test_sample_search_respects_grade_and_subject(sample_corpus_path):
    store = MemoryCorpus.from_jsonl(sample_corpus_path, HashedEmbedder())
    hits = search_textbook(
        "Newton's second law F = ma",
        grade=11,
        subject="Physics",
        top_k=5,
        mode="hybrid",
        backend="sample",
        embedder_name="hashed-offline",
        corpus=store,
    )
    assert hits
    assert all(hit.metadata["grade_level"] == 11 for hit in hits)
    assert all(hit.metadata["subject"] == "Physics" for hit in hits)
    assert hits[0].chunk_id == "p11-newton2"


def test_dense_and_rerank_modes_return_hits(sample_corpus_path):
    store = MemoryCorpus.from_jsonl(sample_corpus_path, HashedEmbedder())
    dense = search_textbook(
        "quadratic formula discriminant",
        grade=11,
        subject="Maths",
        top_k=3,
        mode="dense",
        backend="sample",
        corpus=store,
        embedder_name="hashed-offline",
    )
    reranked = search_textbook(
        "quadratic formula discriminant",
        grade=11,
        subject="Maths",
        top_k=3,
        mode="rerank",
        backend="sample",
        corpus=store,
        embedder_name="hashed-offline",
    )
    assert dense[0].chunk_id == "m11-quadratic"
    assert reranked[0].chunk_id == "m11-quadratic"


def test_live_backend_uses_injected_query_fn():
    def fake_live_query(*, query_embedding, filters, n_results, query_text=""):
        del query_embedding, query_text
        assert filters == {"grade_level": 12, "subject": "Chemistry"}
        return [
            {
                "id": "c12-nernst",
                "text": "The Nernst equation relates cell potential to the reaction quotient.",
                "metadata": {
                    "grade_level": 12,
                    "subject": "Chemistry",
                    "chapter": "Electrochemistry",
                    "page_number": 48,
                    "source_file": "lech102.pdf",
                },
                "distance": 0.91,
            }
        ][:n_results]

    hits = search_textbook(
        "Nernst equation cell potential",
        grade=12,
        subject="Chemistry",
        top_k=1,
        mode="dense",
        backend="supabase",
        embedder_name="hashed-offline",
        live_query=fake_live_query,
    )
    assert hits[0].chunk_id == "c12-nernst"
    assert hits[0].score == 0.91
