# rag-retrieval-eval

A small, reproducible pipeline for **document retrieval and retrieval-augmented generation (RAG)** over scientific text, with an emphasis on **rigorous evaluation**: BM25 vs. dense vs. hybrid retrieval, compared on a public benchmark with bootstrap confidence intervals, plus a RAG layer with verified citations and abstention, served through FastAPI and Docker.

This is a personal portfolio project, not a production system. Its limitations are listed explicitly below.

## Key results

### Public benchmark: SciFact (BEIR), 300 test queries, 5,183 abstracts

Dense model: `BAAI/bge-small-en-v1.5` (384-d, exact FAISS inner-product search). Hybrid: Reciprocal Rank Fusion (k=60) over the top-100 of BM25 and dense. 95% CIs from a bootstrap over queries (2,000 resamples).

| Method | Recall@5 [95% CI] | Precision@5 | MRR [95% CI] | Latency p50 / p95 |
|---|---|---|---|---|
| BM25 | 0.726 [0.675, 0.774] | 0.157 | 0.635 [0.584, 0.684] | 15 / 29 ms |
| Dense | 0.764 [0.716, 0.811] | 0.169 | 0.673 [0.624, 0.720] | 47 / 205 ms |
| Hybrid (RRF) | 0.762 [0.713, 0.809] | 0.167 | 0.684 [0.635, 0.731] | 74 / 249 ms |

Latency is end-to-end per query (including query encoding) on a 4-core laptop CPU (AMD Ryzen 3 2300U), single process, no batching.

Paired bootstrap differences (same queries, 95% CI):

| Comparison | Recall@5 | MRR |
|---|---|---|
| Hybrid − BM25 | +0.036 [0.002, 0.070] | **+0.049 [0.023, 0.076]** |
| Dense − BM25 | +0.038 [−0.009, 0.087] | +0.038 [−0.004, 0.083] |
| Hybrid − Dense | −0.002 [−0.040, 0.036] | +0.011 [−0.021, 0.041] |

**What can and cannot be claimed.** Hybrid retrieval improves MRR over BM25 (the interval excludes zero). The Recall@5 gain is borderline. Dense retrieval alone is not statistically distinguishable from BM25 or from hybrid with 300 queries. Precision@5 is capped near 0.2 because SciFact has about one relevant document per query, so it carries essentially the same signal as Recall@5 and is not independent evidence.

### Own corpus: 8 open-access papers on CLIP/eCLIP, RNA-protein interaction prediction, evaluation metrics, AlphaFold 3 and sequencing (869 chunks)

Only **8 answerable questions** exist so far, so these numbers validate the pipeline and are **not** evidence for any method:

| Method | Recall@5 | Precision@5 | MRR |
|---|---|---|---|
| BM25 | 0.750 | 0.150 | 0.542 |
| Dense | 0.625 | 0.125 | 0.379 |
| Hybrid (RRF) | 0.750 | 0.150 | 0.535 |

One question changes Recall@5 by 12.5 points. The per-question ranks are useful for debugging labels (see Limitations), not for ranking methods.

## RAG layer

Retrieval (hybrid, top-5) feeds a Gemini model (`gemini-3.5-flash-lite`, configurable) with a prompt that:

- treats retrieved passages as untrusted data, not instructions;
- requires answers to rely only on the passages and cite chunk ids like `[paper_01_c026]`;
- returns a fixed token when evidence is insufficient.

Abstention works in two layers:

1. **Retrieval gate (no LLM call).** If the top-1 dense cosine similarity is below a threshold, the system abstains. The threshold (0.6) is **provisional and not calibrated**: on the current 10 questions, the out-of-domain question scored 0.42 while answerable ones scored 0.74–0.92.
2. **LLM abstention.** A question close to the corpus topic but not answered by any passage scored 0.73, so the gate cannot separate it from answerable ones. In an informal run, the LLM abstained on it.

Citations returned by the model are checked against the ids actually retrieved; invented ids are reported as `invalid_citations`. An informal run on the 10 questions produced no invalid citations, and three factual claims were manually checked against the source text. **This is a sanity check, not a systematic faithfulness evaluation.**

## Architecture

```
PDFs ──► extract (PyMuPDF) ──► clean (NFKC, header/footer removal) ──► chunk (1000 chars, 200 overlap)
                                                                           │
                                          ┌────────────────────────────────┤
                                          ▼                                ▼
                                    BM25 index                   bge-small embeddings ──► FAISS (exact)
                                          └──────────────┬─────────────────┘
                                                         ▼
                                              Hybrid retrieval (RRF)
                                                         ▼
                              retrieval gate ──► LLM (grounded prompt) ──► answer + verified citations
                                                         ▼
                                         FastAPI: /health  /query  /metrics
```

Design choices worth knowing:

- **Labels survive re-chunking.** Ground truth stores a verbatim evidence sentence per question, and a validator maps it to whichever chunks contain it. Changing chunk size does not invalidate labels.
- **Embeddings are cached on disk** under a key derived from the model name and corpus text.
- **Exact search** (`IndexFlatIP` on normalized vectors, i.e. cosine) is used because corpora here are small (thousands of vectors).

## Quickstart

Tested with Python 3.12 on Ubuntu 20.04.

```bash
git clone https://github.com/josgiort/rag-retrieval-eval.git
cd rag-retrieval-eval
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=src pytest -q          # 28 tests
```

`requirements.lock` records the exact versions the project was tested with; it is a record, not the install path (the CPU-only PyTorch build needs the index above).

### Reproduce the SciFact benchmark

```bash
PYTHONPATH=src python scripts/run_benchmark.py       # table of 3 methods
PYTHONPATH=src python scripts/run_significance.py    # CIs and paired differences
```

The first run downloads SciFact and encodes 5,183 abstracts (about 35 minutes on a 4-core CPU); embeddings are cached in `artifacts/` afterwards. Outputs go to `results/`.

### Own corpus and RAG

PDFs are **not redistributed**. `data/papers/manifest.csv` lists title and source URL for each paper; download them and save as `data/papers/paper_XX.pdf`, then:

```bash
PYTHONPATH=src python scripts/build_corpus.py          # extract, clean, chunk
PYTHONPATH=src python scripts/validate_questions.py    # maps evidence to chunks, writes qrels
PYTHONPATH=src python scripts/run_own_benchmark.py     # retrieval metrics on own corpus
```

### API

Create a `.env` file (never commit it) with a Gemini API key:

```
GEMINI_API_KEY=your_key_here
```

```bash
PYTHONPATH=src uvicorn rageval.api:app --port 8000
curl -s -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Which statistical test was used to compare eCLIP peaks between cell types?"}'
```

Endpoints: `GET /health`, `POST /query` (answer, abstention flag and reason, sources with titles and snippets, invalid citations, latency), `GET /metrics` (request counts, errors, abstention reasons, p50/p95 latency). Interactive docs at `/docs`.

Optional environment variables: `LLM_MODEL` (default `gemini-3.5-flash-lite`), `MIN_SCORE` (default `0.6`), `PROC_DIR`, `MANIFEST`.

### Docker

The image contains code and dependencies only. Data, embedding cache, model cache and the API key are mounted or passed at runtime.

```bash
docker build -t rag-eval .
docker run --rm -p 8000:8000 --env-file .env \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -v hf-cache:/hf-cache \
  rag-eval
```

The corpus must be built first (previous section), because `data/processed/` is generated locally.

## Repository layout

```
src/rageval/   metrics, data loaders, bm25, dense (FAISS), hybrid (RRF), stats (bootstrap),
               ingest (PDF -> chunks), labels, rag, llm, service, api, telemetry
scripts/       benchmark, significance tests, corpus build, question validation, RAG demo
tests/         28 unit and API tests (no network or model downloads required)
results/       CSV/JSON outputs of the runs reported above
data/          questions.jsonl, manifest.csv (PDFs and processed text are git-ignored)
```

## Limitations

- **The own-corpus benchmark is tiny** (8 answerable questions). It validates the pipeline, not the methods. SciFact provides the statistically meaningful comparison.
- **Labels are incomplete.** Each question is labeled with the chunk that contains its evidence sentence. Other chunks may also answer it. For instance, one question about interpolation in precision-recall space fails for all three retrievers because neighbouring chunks of the same paper answer it equally well. This underestimates recall for every method. Pooled relevance judgments are planned.
- **Statistical scope.** Bootstrap intervals capture query-sampling variability only, not model, corpus or seed variability. Nine paired comparisons were made without multiple-comparison correction, so borderline intervals should be read as indications.
- **One embedding model** was evaluated. No other models, chunk sizes or rerankers were compared.
- **The abstention threshold is uncalibrated** (see above).
- **Generation is not systematically evaluated.** There is no faithfulness or citation-correctness metric yet, only the manual checks described above. Answers depend on a hosted LLM (free tier) whose behaviour can change over time; results were observed with `gemini-3.5-flash-lite` in December 2026.
- **Not production-ready.** No authentication, rate limiting or document-ingestion endpoint; the index is built in memory at startup and the corpus is built by script. Not deployed.
- **LLM outputs are not exactly reproducible** even at temperature 0 (wording changed between two runs of the same question), so `results/rag_demo.jsonl` is a snapshot, not a fixed expectation.

## Roadmap

- Expand to 30–40 questions (including unanswerable ones) with pooled relevance judgments, then recompute the own-corpus table with confidence intervals.
- Systematic generation evaluation: faithfulness, citation correctness, abstention rate.
- Calibrate the abstention threshold on held-out questions.
- Experiment tracking (Weights & Biases) and a written data-drift monitoring strategy.
- Cross-encoder reranking and a document-ingestion endpoint.

## Data and licensing

Code is released under the MIT License. The papers in `data/papers/manifest.csv` belong to their respective authors and publishers and are not redistributed; the license column in the manifest is left as `unknown` where it was not verified. SciFact is loaded from the Hugging Face hub (`BeIR/scifact`).

## References

- SciFact: Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020.
- BEIR: Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS Datasets and Benchmarks 2021.
- Embeddings: BAAI `bge-small-en-v1.5`.
