# Retrieval: BM25 + vectors + RRF

`search_kb` builds an index of the help-centre articles. It crawls them through the Freshdesk API (categories → folders → articles), the same path real ingestion would use. The index is built once per client.

## Components

| Module | What | Why |
|---|---|---|
| `retrieval/text.py` | Unicode-aware tokenizer, stopwords, light stemming | Splits on Unicode categories, because Python's `\w` drops Devanagari vowel signs and would shred `रिफंड` into single letters |
| `retrieval/chunking.py` | Sentence-based chunks with 1-sentence overlap; `whole` = one chunk per article | Each chunk keeps its article ID; the title is prepended to every chunk |
| `retrieval/bm25.py` | BM25 Okapi (k1 = 1.5, b = 0.75) written from scratch | About 40 lines, tested against a hand-computed score |
| `retrieval/embeddings.py` | `HashingEmbedder` (char 3–5-grams hashed into 4,096 dims) and `OllamaEmbedder` (any Ollama embedding model, with an on-disk cache) | The hashing embedder needs no model, so it runs in CI; bge-m3 is a real multilingual model |
| `retrieval/hybrid.py` | `bm25`, `vector` or `hybrid` with Reciprocal Rank Fusion (k = 60), then collapse chunks to articles | RRF combines rankings, not raw scores, so BM25 scores and cosine similarities never need to be put on the same scale |

The vector index is a numpy matrix with exact cosine search. With 60 chunks a vector database would add infrastructure without changing any result. Swapping in Chroma or pgvector would replace `Retriever._vector_ranking` and nothing else.

## Settings for `search_kb`

| Env var | Default | Options |
|---|---|---|
| `KB_RETRIEVER` | `hybrid` | `keyword` (old Freshdesk search), `bm25`, `vector`, `hybrid` |
| `KB_EMBEDDER` | `hashing` | `hashing`, `ollama:bge-m3`, `ollama:<any embedding model>` |
| `KB_CHUNK_WORDS` | `80` | any integer, or `whole` |

## Retrieval eval

`evals/retrieval_queries.jsonl` has 41 labelled queries in 7 groups: exact wording, paraphrase, typos, Hindi, Hinglish, near-duplicate articles, and questions with no answer in the KB (these are excluded from the scores).

```bash
python -m retrieval.evaluate
python -m retrieval.evaluate --embedder ollama:bge-m3 --chunk-words 40,80,whole
```

### Measured with the hashing embedder (20 Dec 2026, 60 articles)

| Config | Recall@5 | MRR | Hit@1 |
|---|---|---|---|
| bm25 | 0.719 | 0.714 | 0.658 |
| vector (hashing) | 0.715 | 0.703 | 0.605 |
| hybrid (hashing) | 0.693 | 0.725 | 0.684 |

For comparison, the old Freshdesk keyword search had a recall@5 of 0.000 on the agent's golden cases.

MRR by query type:

| Config | exact | hindi | hinglish | paraphrase | similar | typo |
|---|---|---|---|---|---|---|
| bm25 | 1.000 | 0.500 | 0.688 | 0.382 | 1.000 | 0.840 |
| vector (hashing) | 0.938 | 0.500 | 0.425 | 0.500 | 1.000 | 0.800 |
| hybrid (hashing) | 1.000 | 0.500 | 0.675 | 0.455 | 1.000 | 0.767 |

What this shows:
- **BM25 alone is strong** on exact wording and on near-duplicate articles.
- **Paraphrases are the weak spot (0.38–0.50).** "Customer's money got deducted" shares few words with "amount debited".
- **Hindi caps at 0.50 for every lexical method.** Two of the four Hindi queries target English-only articles, which needs cross-lingual embeddings.
- **The hashing "vector" is not semantic.** It helps with typos and little else, so hybrid with it is roughly a tie with BM25. A real embedding model is the next variable to measure.
- **Chunk size made no difference here,** because most articles are under 80 words.

### Measured with bge-m3 through Ollama (20 Dec 2026)

| Config | MRR | Exact | Paraphrase | Typo | Hindi | Hinglish | Similar |
|---|---|---|---|---|---|---|---|
| bm25 | 0.714 | 1.000 | 0.382 | 0.840 | 0.500 | 0.688 | 1.000 |
| vector (bge-m3) | **0.921** | 1.000 | **0.864** | 1.000 | **1.000** | 0.625 | 1.000 |
| hybrid 1:1 | 0.844 | 1.000 | 0.597 | 1.000 | 0.875 | **0.750** | 1.000 |
| hybrid 1:2 | 0.853* | 1.000 | 0.629 | 1.000 | 0.875 | **0.750** | 1.000 |
| hybrid 1:3 | 0.860* | 1.000 | 0.652 | 1.000 | 0.875 | **0.750** | 1.000 |

\*Computed from the per-type MRRs and the number of queries of each type, because that run's overall table wasn't saved. The other rows were measured directly, and the same computation reproduces them within 0.001.

A real multilingual embedder fixes exactly what the lexical methods couldn't: paraphrases (0.38 → 0.86) and Hindi queries for English-only articles (0.50 → 1.00). Fusing BM25 back in lowers the overall score even when vectors get 3× the weight, because BM25 is much weaker here. Hybrid only wins on Hinglish. Chunk sizes of 40 and 80 words and whole-article chunks gave the same results, since most articles are short.

### Quality floor in CI

`tests/retrieval` fails the build if BM25 or hybrid (hashing) MRR drops below 0.70.

## Abstaining

With hybrid search, the vector side always returns its nearest articles, so `retrieve:none` rarely fires. When no article actually answers the ticket, the `respond` node must return `answerable=false` and escalate. Golden cases G21 (EMI) and G26 (wrong currency) test exactly this.
