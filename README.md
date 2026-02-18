# nomos-ai — Legal RAG Engine with Hybrid Retrieval & Citation Validation

> **Production-grade Retrieval-Augmented Generation over codified Greek tax legislation — hybrid BM25 + vector search, post-processing citation validation, corpus versioning, and full audit traceability. Built with LangChain, pgvector, FastAPI, and local LLMs.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain 0.3+](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?logo=langchain&logoColor=white)](https://langchain.com/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/pgvector-PostgreSQL_17-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Screenshots

| Streamlit UI — Q&A Interface | FastAPI — Interactive Docs |
|:---:|:---:|
| ![Streamlit UI](docs/screenshots/streamlit_ui.png) | ![API Docs](docs/screenshots/api_docs.png) |

| Retrieval Trace (BM25 + Vector scores) | API JSON Response |
|:---:|:---:|
| ![Retrieval Trace](docs/screenshots/retrieval_trace.png) | ![API Response](docs/screenshots/api_response.png) |

---

## Why This Project Exists

Legal Q&A over Greek tax law has failure modes that generic RAG systems do not address:

- **Semantic chunking breaks legal coherence.** An article stating "paragraph 1 applies except as provided in paragraph 3" cannot be split arbitrarily. The retriever must return the full article as context.
- **Lexical precision is critical.** Greek legal terminology is highly specific — "φορολογητέο εισόδημα" (taxable income) and "καθαρό εισόδημα" (net income) are legally distinct concepts. Dense embeddings alone miss these distinctions; BM25 exact-match retrieval is essential.
- **Laws go stale.** The Income Tax Code (N. 4172/2013) has been amended over 40 times since enactment. An answer citing an outdated article is worse than no answer. The system tracks codified edition dates and surfaces staleness warnings.
- **Hallucinated citations are dangerous.** An LLM confidently citing "Article 99" of a law with 72 articles is not a minor error — it is a critical failure in a legal context.
- **Under-specified questions need clarification, not guesses.** "What is the tax rate?" requires knowing: income type, entity type, residency status, and tax year. The system detects ambiguity and asks for clarification.

**nomos-ai** enforces citations at the architecture level — the system prompt, the post-processing validator, and the response schema all treat citations as non-optional.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                              │
│                                                                     │
│  User Query                                                         │
│      │                                                              │
│      ▼                                                              │
│  ┌──────────────────┐                                               │
│  │   Guardrails     │── off-topic → reject                         │
│  │                  │── under-specified → clarification request     │
│  └──────────────────┘                                               │
│      │                                                              │
│      ▼                                                              │
│  ┌──────────────────────────────────────────┐                       │
│  │           Hybrid Retriever               │                       │
│  │                                          │                       │
│  │  ┌──────────────┐   ┌─────────────────┐  │                       │
│  │  │ BM25         │   │ pgvector        │  │                       │
│  │  │ (lexical)    │   │ (cosine sim)    │  │                       │
│  │  │ Greek-norm.  │   │ e5-large 1024d  │  │                       │
│  │  └──────┬───────┘   └────────┬────────┘  │                       │
│  │         └─────────┬──────────┘           │                       │
│  │              ┌────▼─────┐                │                       │
│  │              │   RRF    │ 1/(k+rank)     │                       │
│  │              └────┬─────┘                │                       │
│  └───────────────────┼──────────────────────┘                       │
│                      │ Top-N articles + RetrievalTrace[]             │
│      ▼                                                              │
│  ┌──────────────────┐                                               │
│  │  LLM Call        │── system prompt enforces citation format      │
│  │  (configurable)  │── responds in English with Greek references   │
│  └──────────────────┘                                               │
│      │                                                              │
│      ▼                                                              │
│  ┌──────────────────┐                                               │
│  │ Citation         │── reject article numbers not in retrieved set │
│  │ Validator        │                                               │
│  └──────────────────┘                                               │
│      │                                                              │
│      ▼                                                              │
│  ┌──────────────────┐                                               │
│  │  Disclaimer +    │── legal disclaimer injection                  │
│  │  Audit Logger    │── query_hash · chunk_ids · model_id · corpus  │
│  └──────────────────┘                                               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Article-level chunking** | Greek law articles (Άρθρα) are the atomic legal unit. Splitting mid-article destroys legal coherence. L1 sub-chunks are used for retrieval recall only — the LLM always receives the full parent article. |
| **Hybrid retrieval (BM25 + vector)** | Legal queries contain exact terminology that dense embeddings underweight. BM25 captures lexical matches; Reciprocal Rank Fusion (k=60) combines both signals without score normalization. |
| **Corpus versioning** | Answers must reference a specific codified edition date — not "the law" but "the law as of 02.01.2026". Each ingestion run is recorded with SHA-256 checksum and timestamp. |
| **Post-processing citation validator** | The LLM is prevented from citing article numbers not present in the retrieved context, eliminating hallucinated legal references. |
| **`corpus_stale` flag** | If a newer codified edition exists that has not been re-indexed, every response carries an explicit staleness warning. |
| **`html.parser` over `lxml`** | The source HTML (LibreOffice-generated) is malformed. `lxml` restructures the DOM and hides article boundaries; `html.parser` preserves the original structure, yielding 72 articles vs. 43. |

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM** | [Ollama](https://ollama.com/) (Llama 3.2 / 3.1) | Local inference — no API keys, no data leaves your machine |
| **Embeddings** | [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 1024-dim multilingual embeddings with `query:`/`passage:` instruction prefixes |
| **Vector Store** | PostgreSQL 17 + [pgvector](https://github.com/pgvector/pgvector) | Cosine similarity search over article embeddings |
| **Lexical Retrieval** | [rank-bm25](https://github.com/dorianbrown/rank_bm25) (BM25Okapi) | Accent-normalized Greek text tokenization |
| **Orchestration** | [LangChain](https://langchain.com/) 0.3+ | Chain composition and LLM abstraction |
| **API** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn | Async REST API with OpenAPI docs |
| **UI** | [Streamlit](https://streamlit.io/) | Interactive Q&A interface with retrieval trace visualization |
| **HTML Parsing** | BeautifulSoup4 | Article boundary detection in codified law HTML |
| **Database** | PostgreSQL 17 (Docker) | Chunks, embeddings, corpus versions, audit logs |
| **Data Source** | [publicrevenue.gr](https://www.publicrevenue.gr/) | Official codified editions of Greek tax law |
| **Environment** | Conda + Python 3.11 | Reproducible dependency management |

---

## Retrieval Strategy

### BM25 (Lexical)

Greek text is normalized before tokenization: lowercased, diacritics stripped via `unicodedata.normalize('NFD')`, punctuation removed. This makes retrieval accent-insensitive — essential for Greek legal text where the same term appears with and without tone marks across editions.

```python
tokens = strip_accents(lowercase(text)).split()
BM25Okapi(tokenised_corpus).get_scores(query_tokens)
```

### Vector Retrieval (Semantic)

Embeddings use `intfloat/multilingual-e5-large` (1024 dimensions, trained on 94 languages). The instruction-tuned variant with `query:`/`passage:` prefixes significantly improves retrieval precision:

```python
query_embedding = encode("query: " + user_question)
doc_embedding   = encode("passage: " + article_text)
similarity      = 1 - cosine_distance(query_embedding, doc_embedding)
```

### Reciprocal Rank Fusion (RRF)

RRF combines BM25 and vector rankings without score normalization — a critical property since BM25 scores are unbounded while cosine similarity is bounded [0, 1]:

```
rrf_score(d) = 1/(k + rank_bm25(d)) + 1/(k + rank_vector(d))
k = 60  (from the original Cormack et al. RRF paper)
```

Each result carries a full `RetrievalTrace`: BM25 rank/score/matched terms, vector rank/score, RRF score, and final rank — fully transparent for debugging and evaluation.

---

## Chunking Strategy

| Level | Unit | Created | Purpose |
|---|---|---|---|
| **L0** | Full article (Άρθρο) | Always | LLM context — legal coherence preserved |
| **L1** | Paragraph (παράγραφος) | When article > 450 words or has numbered paragraphs | Retrieval recall — sub-chunks improve BM25/vector hit rate |

L1 chunks carry a `parent_chunk_id` linking to their L0 article. During context assembly, retrieved L1 chunks are **upgraded** to their parent L0 article — the LLM never sees a partial article.

Amendment notes ("Replaced by N. XXXX/YYYY...") are extracted and stored as a structured `amendment_notes` field, preserving legislative history.

---

## Corpus Versioning

Greek laws are codified periodically. Each edition carries a visible date string on the source page. The ingestion pipeline extracts this date and manages versioning:

```
fetched_date > stored_date  →  re-index triggered, previous version marked "superseded"
fetched_date = stored_date  →  no-op, corpus is current
no stored record            →  first ingestion, proceed
```

Each ingestion run records: law ID, codified edition date, SHA-256 checksum of source HTML, article count, chunk count, and status. This enables answering: *"what did the corpus look like when this answer was generated?"*

---

## Citation Validation

Every answer enforces a strict citation format:

```
Law N. 4172/2013, Article 15 — Tax rates, codified edition 02.01.2026
```

The post-processing validator extracts all article number patterns from the LLM response and cross-references them against the retrieved chunk IDs. Any cited article not in the retrieved set is flagged as `hallucinated_citations` in the API response — visible to both the UI and the consuming application.

---

## Quickstart

### Prerequisites

- Python 3.11+ (Conda recommended)
- Docker (for PostgreSQL + pgvector)
- [Ollama](https://ollama.com/) installed locally

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/your-username/nomos-ai.git
cd nomos-ai

conda env create -f environment.yml
conda activate rag_kfe
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env — set DATABASE_URL and LLM provider
# Default: Ollama (no API key needed)
```

### 3. Start PostgreSQL with pgvector

```bash
docker run -d --name nomos_postgres \
  -e POSTGRES_USER=nomos \
  -e POSTGRES_PASSWORD=nomos_dev \
  -e POSTGRES_DB=nomos_ai \
  -p 5432:5432 \
  pgvector/pgvector:pg17
```

### 4. Pull an Ollama Model

```bash
ollama pull llama3.2
# Or for better quality: ollama pull llama3.1:8b
```

### 5. Initialize Database Schema

```bash
python scripts/seed_db.py
```

### 6. Ingest the Income Tax Code (KFE)

```bash
python scripts/ingest.py --law KFE
```

This fetches the latest codified edition, parses 72 articles, creates L0/L1 chunks, embeds with multilingual-e5-large, writes to pgvector, and builds the BM25 index.

### 7. Launch the Application

```bash
# Terminal 1 — API
uvicorn apps.api.main:app --reload --port 8000

# Terminal 2 — UI
streamlit run apps/ui/app.py
```

- Streamlit UI: [http://localhost:8501](http://localhost:8501)
- API docs (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)

### Docker Compose (Full Stack)

```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Submit a question, receive an answer with citations and retrieval traces |
| `GET` | `/sources` | List all indexed laws with corpus metadata and version info |
| `GET` | `/health` | System health: database connectivity, corpus status, staleness check |

### Example Request

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the income tax rates for individuals?", "pillar": "KFE"}'
```

### Example Response

```json
{
  "query_id": "a1b2c3d4_1708123456",
  "answer": "According to Article 15 of the Income Tax Code (N. 4172/2013), individual income tax rates are progressive...",
  "citations": [
    {
      "law_display": "N. 4172/2013",
      "article_number": "15",
      "article_title": "Tax rates",
      "codified_as_of": "2026-01-02",
      "source_url": "https://...",
      "formatted": "N. 4172/2013, Article 15 — Tax rates, codified edition 02.01.2026"
    }
  ],
  "retrieval_traces": [...],
  "corpus_stale": false,
  "model_id": "ollama/llama3.2",
  "hallucinated_citations": []
}
```

---

## Supported Laws

| Pillar | Law | Title | Status |
|---|---|---|---|
| `KFE` | N. 4172/2013 | Income Tax Code (Κώδικας Φορολογίας Εισοδήματος) | Indexed — 72 articles, 203 chunks |
| `KFD` | N. 5104/2024 | Tax Procedures Code (Κώδικας Φορολογικής Διαδικασίας) | Planned |
| `VAT` | N. 2859/2000 | VAT Code (Κώδικας ΦΠΑ) | Planned |
| `ENFIA` | N. 4223/2013 | Unified Property Tax (ΕΝΦΙΑ) | Planned |

Adding a new law requires one entry in `LAW_URLS` (fetcher) and one entry in `LAW_REGISTRY` (pipeline). The parser, chunker, embedder, and retriever are law-agnostic by design.

---

## Project Structure

```
nomos-ai/
├── apps/
│   ├── api/                    FastAPI application
│   │   ├── main.py             App factory, CORS, router registration
│   │   ├── routers/
│   │   │   ├── ask.py          POST /ask — main Q&A endpoint
│   │   │   ├── sources.py      GET /sources — corpus metadata
│   │   │   └── health.py       GET /health — system health check
│   │   ├── schemas/
│   │   │   └── models.py       Pydantic request/response models
│   │   └── middleware/
│   │       └── audit.py        Request/response audit logging
│   └── ui/
│       └── app.py              Streamlit Q&A interface
│
├── packages/
│   ├── ingestion/              Data ingestion pipeline
│   │   ├── pipeline.py         Orchestrator: fetch → parse → chunk → embed
│   │   ├── fetchers/
│   │   │   ├── base.py         HTTP client with retry logic
│   │   │   └── enomothesia.py  publicrevenue.gr fetcher + encoding handler
│   │   ├── parsers/
│   │   │   └── html_parser.py  Article boundary detection in codified HTML
│   │   ├── chunker.py          L0/L1 chunking with amendment extraction
│   │   ├── embedder.py         multilingual-e5-large embedding + pgvector write
│   │   ├── versioning.py       Corpus version tracking (codified edition dates)
│   │   └── db.py               PostgreSQL connection management
│   │
│   └── rag/                    Retrieval-Augmented Generation engine
│       ├── chains/
│       │   └── qa_chain.py     Main RAG chain: retrieval → LLM → validation
│       ├── retrievers/
│       │   ├── hybrid_retriever.py  BM25 + vector + RRF fusion
│       │   ├── bm25_retriever.py    Accent-normalized Greek BM25
│       │   └── vector_retriever.py  pgvector cosine similarity search
│       ├── guardrails.py       Input validation, scope checking, disclaimers
│       ├── llm_config.py       LLM provider configuration (Ollama/OpenAI/Anthropic)
│       ├── article_titles_en.py English translations of all 72 KFE article titles
│       └── prompts/
│           └── qa_system.txt   System prompt template with citation rules
│
├── scripts/
│   ├── ingest.py               CLI entry point for corpus ingestion
│   ├── seed_db.py              Database schema initialization
│   └── evaluate.py             Retrieval quality evaluation suite
│
├── tests/
│   └── unit/                   Unit tests for guardrails, citations, retrieval
│
├── data/
│   ├── raw/                    Source HTML snapshots (gitignored)
│   ├── processed/              Serialized BM25 indexes (gitignored)
│   └── evaluation/             Curated test sets
│
├── docker-compose.yml          Full-stack deployment
├── environment.yml             Conda environment specification
├── pyproject.toml              Project metadata and dependencies
└── .env.example                Environment variable template
```

---

## Evaluation

The evaluation suite runs curated question-answer pairs against the live system:

| Metric | Description |
|---|---|
| `hit@1` | Top-1 retrieved article matches the expected article |
| `hit@3` | At least one of top-3 retrieved articles is relevant |
| `MRR` | Mean Reciprocal Rank of first relevant article |
| `citation_precision` | Fraction of cited articles that are actually relevant |
| `hallucination_rate` | Fraction of answers containing ungrounded citations |

```bash
python scripts/evaluate.py --law KFE --output results/eval.json
```

---

## Design Principles

**Legal fidelity over retrieval convenience.** The system never truncates an article to fit a token budget. It retrieves whole articles and manages context window pressure at the chain level.

**Auditability as a first-class feature.** Every response carries a traceable chain: user query → retrieved chunk IDs → codified edition date → model version → full retrieval scores.

**Fail explicitly, not silently.** Under-specified queries trigger clarification requests. Stale corpora surface warning flags. Unverifiable citations are flagged in the response.

**Separation of concerns.** The ingestion pipeline writes to the database; the RAG engine reads from it. No shared in-memory state — re-indexing requires no service restart.

**Local-first by default.** Ollama for LLM inference, local embeddings, PostgreSQL in Docker. The entire system runs on a single machine with no external API dependencies.

---

## Limitations and Future Work

- The HTML parser targets the current structure of publicrevenue.gr. DOM layout changes require updating the article boundary selectors — the code fails loudly, not silently.
- Amendment note extraction uses regex heuristics. Complex nested amendment chains are stored as raw text but not yet parsed into a structured graph.
- Evaluation is based on a curated test set. RAGAS faithfulness scoring (LLM-as-judge) is planned but not yet integrated.

**Roadmap:**
- KFD (N. 5104/2024) ingestion + query router for income vs. procedural queries
- RAGAS integration for automated faithfulness evaluation
- Scheduled ingestion via GitHub Actions with corpus freshness badge
- Amendment graph: structured representation of article modification history
- Multi-turn conversation with session context

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

> **Legal Disclaimer** — This system provides legal information for educational and informational purposes only. It does not constitute legal advice. Always consult a licensed Greek tax professional for specific legal matters.
