import math

import httpx
import numpy as np
import pytest
import respx

from retrieval.bm25 import BM25
from retrieval.chunking import chunk_article, split_sentences
from retrieval.embeddings import HashingEmbedder, OllamaEmbedder, make_embedder
from retrieval.evaluate import load_queries, run_config, seed_articles
from retrieval.hybrid import Retriever, chunks_to_articles, reciprocal_rank_fusion
from retrieval.text import tokenize


def test_tokenize_normalizes_and_drops_stopwords():
    assert tokenize("The Refunds are DELAYED for my UPI payments") == ["refund", "delay", "upi", "payment"]


def test_tokenize_keeps_hindi_and_identifiers():
    assert tokenize("रिफंड की स्थिति order_H12 INVALID_IFSC") == [
        "रिफंड",
        "की",
        "स्थिति",
        "order",
        "h12",
        "invalid",
        "ifsc",
    ]


def test_bm25_matches_hand_computed_score():
    docs = ["refund timeline", "settlement timeline", "chargeback"]
    bm25 = BM25(docs, k1=1.5, b=0.75)
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 2 / (5 / 3))
    expected = idf * 1 * 2.5 / (1 + norm)
    assert bm25.search("refund", 3) == [(0, pytest.approx(expected))]


def test_bm25_rare_terms_weigh_more():
    bm25 = BM25(["refund upi", "refund card", "refund netbanking", "chargeback upi"])
    assert bm25.idf["chargeback"] > bm25.idf["refund"]
    assert bm25.search("refund chargeback", 1)[0][0] == 3


def test_bm25_no_overlap_returns_nothing():
    assert BM25(["refund timeline"]).search("kyc documents") == []


def test_split_sentences_handles_hindi_danda():
    assert split_sentences("पहला वाक्य। दूसरा वाक्य। Third one.") == ["पहला वाक्य।", "दूसरा वाक्य।", "Third one."]


def test_chunking_respects_size_and_overlap():
    body = " ".join(f"Sentence number {i} has five words." for i in range(10))
    chunks = chunk_article({"id": 1, "title": "T", "body": body}, max_words=12, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 12 for c in chunks)
    assert chunks[1].text.startswith(chunks[0].text.split(". ")[-1].rstrip())
    assert {c.article_id for c in chunks} == {1}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_whole_article_chunking():
    chunks = chunk_article({"id": 2, "title": "Title", "body": "a. b. c."}, max_words=None)
    assert len(chunks) == 1 and chunks[0].indexed_text == "Title\na. b. c."


def test_rrf_exact_values_and_agreement_wins():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2] == pytest.approx(1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[3] > fused[2]


def test_chunks_collapse_to_best_article_rank():
    from retrieval.chunking import Chunk

    chunks = [Chunk(10, 0, "", ""), Chunk(20, 0, "", ""), Chunk(10, 1, "", "")]
    assert chunks_to_articles([(2, 0.9), (1, 0.8), (0, 0.7)], chunks) == [(10, 0.9), (20, 0.8)]


async def test_hashing_embedder_is_unit_norm_deterministic_and_typo_tolerant():
    embedder = HashingEmbedder()
    vecs = await embedder.embed(["refund timeline", "refnd timline", "kyc documents", "refund timeline"])
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert np.allclose(vecs[0], vecs[3])
    assert vecs[0] @ vecs[1] > vecs[0] @ vecs[2] + 0.2


def test_make_embedder():
    assert make_embedder("hashing").name.startswith("hashing")
    assert make_embedder("ollama:bge-m3").name == "ollama/bge-m3"
    with pytest.raises(ValueError):
        make_embedder("openai")


@respx.mock
async def test_ollama_embedder_batches_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr("retrieval.embeddings.CACHE_DIR", tmp_path)
    route = respx.post("http://ollama.test/api/embed").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={
                "embeddings": [[1.0, float(i)] for i in range(len(__import__("json").loads(request.content)["input"]))]
            },
        )
    )
    embedder = OllamaEmbedder("bge-m3", base_url="http://ollama.test", batch_size=2)
    first = await embedder.embed(["a", "b", "c", "a"])
    assert route.call_count == 2
    assert first.shape == (4, 2) and np.allclose(first[0], first[3])
    again = OllamaEmbedder("bge-m3", base_url="http://ollama.test", batch_size=2)
    await again.embed(["a", "b", "c"])
    assert route.call_count == 2


def test_vector_methods_need_an_embedder():
    with pytest.raises(ValueError):
        Retriever(seed_articles(), None, "hybrid")


async def test_bm25_retriever_finds_exact_article():
    retriever = await Retriever(seed_articles(), None, "bm25").build()
    result = await retriever.search("contest a chargeback proof of delivery", 5)
    assert result.article_ids[0] == 5006
    assert retriever.name == "bm25-chunk80"


async def test_hybrid_exposes_both_rankings():
    retriever = await Retriever(seed_articles(), HashingEmbedder(), "hybrid").build()
    result = await retriever.search("refund timeline upi", 5)
    assert set(result.debug) == {"bm25", "vector"}
    assert len(result.article_ids) == len(set(result.article_ids)) == 5


def test_query_set_is_valid_and_covers_every_kind():
    queries = load_queries()
    assert len(queries) >= 40
    assert {q["kind"] for q in queries} == {"exact", "paraphrase", "typo", "hindi", "hinglish", "similar", "none"}


@pytest.mark.parametrize("method, floor", [("bm25", 0.70), ("hybrid", 0.70)])
async def test_retrieval_quality_floor(method, floor):
    result = await run_config(method, "hashing", 80, load_queries())
    assert result["summary"]["mrr"] >= floor


def test_weighted_rrf_lets_the_stronger_ranker_win():
    equal = reciprocal_rank_fusion([[1, 2], [2, 1]])
    assert equal[0][1] == equal[1][1]
    weighted = reciprocal_rank_fusion([[1, 2], [2, 1]], weights=[1.0, 2.0])
    assert weighted[0][0] == 2
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], weights=[1.0, 2.0])


async def test_weighted_hybrid_name():
    retriever = Retriever(seed_articles(), HashingEmbedder(), "hybrid", weights=(1.0, 3.0))
    assert retriever.name == "hybrid+hashing-char35-4096-w1:3-chunk80"


@respx.mock
async def test_query_embeddings_skip_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("retrieval.embeddings.CACHE_DIR", tmp_path)
    route = respx.post("http://ollama.test/api/embed").mock(
        return_value=httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
    )
    embedder = OllamaEmbedder("bge-m3", base_url="http://ollama.test")
    await embedder.embed(["q"], cache=False)
    await embedder.embed(["q"], cache=False)
    assert route.call_count == 2
    assert not list(tmp_path.iterdir())
