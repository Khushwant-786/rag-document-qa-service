# RAG Document Q&A Service

A **modular retrieval backend** that indexes a document corpus and serves
grounded, cited answers to natural-language questions. The system splits
documents into ~500-character chunks, retrieves the most relevant chunks with a
**hybrid BM25 + vector search** algorithm, and generates an answer with an LLM
that is constrained to the retrieved context and instructed to abstain when the
answer is out of scope.

The design goal is separation of concerns: **ingestion**, **retrieval** and
**generation** are decoupled into independently testable, reusable modules. A
thin Streamlit layer is a client of that backend, not part of it.

---

## Architecture

Three decoupled stages, each a reusable module with a narrow interface:

```
                 ┌──────────────┐      ┌───────────────┐      ┌───────────────┐
  documents ───► │  INGESTION   │ ───► │   RETRIEVAL   │ ───► │  GENERATION   │ ───► cited answer
  (.md corpus)   │  ingest.py   │      │    rag.py     │      │    rag.py     │
                 └──────────────┘      └───────────────┘      └───────────────┘
                   chunk + embed        BM25 + FAISS (RRF)      Gemini + prompt
                   -> FAISS index        -> ranked chunks        + abstention rule
```

| Stage | Module | Responsibility |
|-------|--------|----------------|
| **Ingestion** | `ingest.py` | Load the corpus, split into ~500-char overlapping chunks, embed with MiniLM, persist a FAISS vector index to `storage/`. Run once, offline. |
| **Retrieval** | `rag.py` (`RAGAssistant.semantic` / `keyword` / `hybrid`) | Rebuild the BM25 index over the same chunks, query FAISS for semantic neighbours, and fuse the two ranked lists with Reciprocal Rank Fusion. |
| **Generation** | `rag.py` (`RAGAssistant.answer`) | Format retrieved chunks into a prompt template, call the Gemini LLM, and return the answer plus the source files it was grounded in. |
| **Client (UI)** | `app.py` | Streamlit front end. Depends on the backend via a single `RAGAssistant` object; carries no retrieval or generation logic itself. |

Because the modules are decoupled, each can be exercised in isolation — the
retrieval-fusion algorithm is unit-tested (`tests/`) with no LLM, no network,
and no large index required.

---

## Retrieval algorithm — hybrid BM25 + FAISS with Reciprocal Rank Fusion

Keyword search (BM25) is precise on exact terms; vector search (FAISS over
MiniLM embeddings) recalls paraphrases and synonyms. The backend runs **both**
retrievers and fuses their ranked lists with **Reciprocal Rank Fusion (RRF)**,
which combines ranked lists using only *rank position* — so it needs no score
normalisation between the two very different scoring scales.

Each document's fused score is:

```
score(doc) = Σ over lists   weight_list / (RRF_K + rank)
```

- `rank` — the document's 0-based position in that retriever's list.
- `RRF_K = 60` — standard smoothing constant (dampens the gap between top ranks).
- weights — `W_SEMANTIC = 0.6`, `W_KEYWORD = 0.4`, biasing fusion toward
  semantic recall while keeping keyword precision.

A document that ranks well in **both** lists accumulates two contributions and
rises to the top — exactly the behaviour asserted in `tests/test_retrieval.py`.
Documents are then sorted by fused score (descending) and the top-`k` returned.

## Generation — grounded, cited, and abstaining

- **FAISS vector index**: MiniLM (`all-MiniLM-L6-v2`) embeddings stored in a
  FAISS index built by `ingest.py` and loaded at query time.
- **Prompt template**: retrieved chunks are injected into a template that
  instructs the **Gemini** LLM to answer using *only* the supplied context and
  to cite the source file(s) in square brackets, e.g. `[leave_policy.md]`.
- **Out-of-scope abstention rule**: when the answer is not present in the
  retrieved context, the model is instructed to reply with a fixed refusal
  ("I don't have that information in the handbook.") rather than hallucinate.

---

## Retrieval evaluation

`evaluate.py` measures Hit@1 / Hit@3 over a mixed set of literal and
paraphrased questions, comparing keyword-only vs semantic vs hybrid retrieval
(results in `outputs/eval_metrics.json`):

| Retriever | Hit@1 | Hit@3 |
|-----------|:-----:|:-----:|
| Keyword (BM25) | **0.63** | 0.88 |
| Semantic (FAISS) | 0.94 | 1.00 |
| **Hybrid (BM25 + FAISS, RRF)** | **0.94** | **1.00** |

Hybrid retrieval lifts **top-1 hit rate from 0.63 (keyword) to 0.94** while
retaining keyword precision on exact-term queries.

---

## Running it

Requires Python 3.10+.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the FAISS index from the corpus (ingestion stage)
python ingest.py

# 3. Run the app (needs a Gemini API key for the generation stage;
#    set GOOGLE_API_KEY, or drop it in _secrets/gemini_key.txt)
streamlit run app.py

# One-off query from the command line:
python rag.py "How much vacation time do I get?"

# Reproduce the retrieval evaluation:
python evaluate.py

# Run the unit tests (no API key / network / large index needed):
pytest tests/ -q
```

---

## Repository structure

```
rag-document-qa-service/
├── ingest.py                 # INGESTION: corpus -> chunks -> embeddings -> FAISS index
├── rag.py                    # RETRIEVAL + GENERATION: BM25 + FAISS + RRF fusion, Gemini answering
├── app.py                    # Streamlit client over the RAGAssistant backend
├── evaluate.py               # Retrieval + answer + abstention evaluation harness
├── tests/
│   └── test_retrieval.py     # Unit tests for the RRF fusion algorithm (no network/keys)
├── data/
│   └── docs/                 # Source document corpus (.md)
├── storage/
│   └── faiss_index/          # Persisted FAISS vector index (built by ingest.py)
├── outputs/
│   └── eval_metrics.json     # Retrieval evaluation results
├── requirements.txt
├── LICENSE
└── .gitignore
```

## License

MIT — see [LICENSE](LICENSE).
