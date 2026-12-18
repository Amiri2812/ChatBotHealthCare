# Technical contract — ChatBotHealthCare

**Project:** S1 — ChatBotHealthCare  
**Institution:** ENSA Fès · ISDIA 3 · NLP · 2026–2027  
**Version:** 0.1 — draft to be validated by the five teams  
**Repository:** `Amiri2812/ChatBotHealthCare` · branch `main`

> This document defines the shared interfaces between the five teams. The corpus schema and the `retrieve()` interface follow the agreed project brief. Interfaces and implementation choices marked **PROPOSED** must be confirmed by the responsible teams before being considered final. Team members must announce breaking changes before implementation.

## 1. Project scope

ChatBotHealthCare is a multilingual healthcare information assistant supporting French (`fr`), English (`en`) and Arabic (`ar`). It combines NLP, semantic and lexical retrieval, LLMs and MLOps.

It is an academic prototype for general medical information, not a healthcare professional, diagnostic system or prescription tool. Its answers must be grounded in appropriate sources. When evidence is insufficient, the system must acknowledge the limitation. It must also provide a safe response to potentially urgent situations without relying exclusively on the RAG or LLM.

### 1.1 Logical architecture

```mermaid
flowchart TD
    U[User] --> F[Frontend]
    F --> B[Backend API]
    B --> N[NLP: language, intent, entities]
    N --> S[Safety and routing]
    S -->|Unsafe or urgent request| A[Safe response]
    S -->|Information request| R[RAG retriever]
    R --> L[LLM with retrieved context]
    L --> V[Response and citation validation]
    A --> B2[API response]
    V --> B2
    B2 --> F
    D[Validated medical corpus] --> I[Chunking and indexing]
    I --> R
    M[MLOps and evaluation] -.-> I
    M -.-> R
    M -.-> B
```

The backend orchestrates the modules. The retriever is independent from the LLM provider and must not generate medical answers.

## 2. Responsibilities and ownership

| Team | Members | Responsibility | Main deliverables |
|---|---|---|---|
| Data | Farah, Aya | Collection, cleaning, preparation, annotation and data quality | Medical corpus, evaluation datasets, source documentation |
| RAG | Abdelhadi (Abdo), Douae | Chunking, embeddings, vector and lexical search, hybrid retrieval and evaluation | Retriever, indexes, experiments and tests |
| NLP | Doha, Maroua | Language processing, intent classification and NER | NLP predictions, labels, model artifacts and tests |
| LLM / backend | Aicha, Abderrahmane | LLM adapters, safety, backend, orchestration and integration | Backend API, response generation, safety and citations |
| Frontend / MLOps | Smail, Abdelhafid | User interface, pipelines, monitoring and deployment | Frontend, tracking, reproducibility and deployment |

### 2.1 Repository boundaries

The following is the intended ownership mapping; shared files must be coordinated with their responsible team.

| Area | Primary owner |
|---|---|
| `src/data/`, `data/raw/`, `data/processed/`, `data/evaluation/`, `tests/data/` | Data team |
| `src/rag/`, `artifacts/vectorstore/`, `notebooks/03_rag_experiments.ipynb`, `tests/rag/` | RAG team |
| `src/nlp/`, `tests/nlp/` | NLP team |
| `src/llm/`, `src/chatbot/`, `app/`, `tests/llm/`, `tests/chatbot/` | LLM / backend team |
| `frontend/`, `mlops/`, `src/monitoring/`, `tests/frontend/`, `tests/monitoring/` | Frontend / MLOps team |
| `src/common/`, `src/training/`, `tests/integration/`, shared configuration and documentation | Coordinate with the relevant teams |

The RAG team's Python files are `__init__.py`, `chunking.py`, `embeddings.py`, `vectorstore.py`, `lexical_search.py`, `retriever.py`, and `evaluate_rag.py`, under `src/rag/`.

Changes to `requirements.txt`, `requirements-medgemma.txt`, `config.yaml`, `params.yaml`, `.gitignore`, `dvc.yaml` (when introduced), Docker files, and CI workflows must be coordinated. Do not overwrite another team's work. Every binôme maintains tests and documentation for its own module.

## 3. Common conventions

- Python source code, identifiers, interfaces and technical documentation use English consistently. User-facing content supports all three languages.
- Text files and datasets use UTF-8. Preserve Arabic characters and accented French.
- Language codes: `fr`, `en`, `ar`; no country variations in the first version.
- Paths are repository-relative, and code must work on Windows and Linux. Use `pathlib` where possible.
- IDs are stable, unique within their dataset or collection, and not based on array positions alone.
- Dates use ISO 8601 (for example, `2026-12-18`). Timestamps, where required, use UTC with an explicit timezone.
- Keys, secrets, API tokens, patient identifiers and confidential clinical records must not be committed, indexed or logged.
- Use fictitious fixtures for tests. Keep them separate from the production corpus and mark them clearly.
- **PROPOSED:** Python 3.11 as the initial common environment; confirm with all dependency and deployment owners before pinning the version.

## 4. Data → RAG contract

### 4.1 Medical corpus

**Producer:** Farah and Aya.  
**Consumers:** RAG team; other teams where appropriate.  
**Path:** `data/processed/medical_corpus.jsonl`

Format: JSON Lines (JSONL), UTF-8, one valid JSON object per non-empty line. Required keys:

| Field | Type | Meaning and constraints |
|---|---|---|
| `doc_id` | string | Non-empty, stable, unique document ID |
| `title` | string | Document title |
| `language` | string | `fr`, `en`, or `ar` |
| `content` | string | Cleaned, non-empty document text; preserve useful structure |
| `source` | string | Name of the publishing organization or source |
| `url` | string | Original source URL, preferably HTTPS |
| `category` | string | Document topic; vocabulary to be agreed by the data team |
| `updated_at` | string or null | Source update date in ISO 8601, or `null` if not available (**PROPOSED**; do not invent dates) |
| `retrieved_at` | string | Date of collection in ISO 8601 |

Example (fictional fixture only; never use it as a medical source):

```json
{"doc_id":"mock_001","title":"Le diabète","language":"fr","content":"Ce document fictif est utilisé uniquement pour tester le module documentaire.","source":"MOCK","url":"https://example.invalid/diabete","category":"endocrinologie","updated_at":null,"retrieved_at":"2026-12-18"}
```

### 4.2 Data quality and source policy

The data team validates document uniqueness, language, encoding, required fields, source provenance and content before publication. It removes duplicates, navigation boilerplate, secrets and personal data, while retaining meaningful sections, medical terms, numbers and negations.

Use quality-reviewed and traceable medical sources, such as public health institutions or other authoritative sources selected by the data team. Record source provenance and usage/license constraints in `docs/DATA_SOURCES.md`. Never fabricate citations, URLs or publication dates. Avoid using unverified generated text as a medical knowledge source.

The corpus version must be identifiable (DVC revision, file hash or equivalent). Do not overwrite a dataset version without notifying its consumers. The data team should deliver the final schema, samples in each language, and an account of missing fields or exclusions.

### 4.3 Retrieval evaluation set

**Producer:** Data team, with RAG team's review.  
**Path:** `data/evaluation/retrieval_test.jsonl`

**PROPOSED** record structure:

```json
{"query_id":"q_001","question":"Question fictive sur le diabète","language":"fr","relevant_doc_ids":["mock_001"],"split":"validation"}
```

| Field | Type | Constraint |
|---|---|---|
| `query_id` | string | Unique query identifier |
| `question` | string | Non-empty question |
| `language` | string | `fr`, `en`, or `ar` |
| `relevant_doc_ids` | list of strings | IDs referencing documents in the corresponding corpus version |
| `split` | string | `validation` or `test`; fixed before experiments |

Validation is used for hyperparameter selection. Final test questions remain held out until the retrieval method is selected. The dataset must be versioned with the corpus and contain evaluation examples in each language, including cross-lingual retrieval when possible. Queries explicitly annotated as having no relevant source may have an empty relevance list; report them separately for abstention evaluation.

## 5. RAG internal contract

### 5.1 Chunk record

**PROPOSED** internal format; the RAG team owns its implementation.

| Field | Type | Meaning |
|---|---|---|
| `chunk_id` | string | Stable, unique passage ID for a given chunking configuration and corpus version |
| `doc_id` | string | Original document ID |
| `content` | string | Non-empty passage text |
| `title`, `source`, `url`, `language`, `category` | string | Original metadata |
| `chunk_index` | integer | Zero-based passage index within the document |

Preserve source metadata in storage. Chunk length and overlap must be based on the applicable tokenizer, accounting for model limits and any required prefixes or special tokens. Avoid silent truncation. Embeddings from different models must not be mixed in the same collection.

### 5.2 Retrieval configuration

The RAG team will compare lexical TF-IDF (and BM25 if feasible), semantic retrieval using `intfloat/multilingual-e5-small` and `BAAI/bge-m3`, and hybrid retrieval. Evaluate multiple chunk sizes and `top_k` values, and justify the selected configuration from validation results rather than assuming a single method is best.

ChromaDB is the planned persistent vector store. Index identity must include the corpus version, embedding model and chunking configuration. Index construction must be idempotent; do not silently duplicate passages during repeated indexing or reuse an incompatible index.

## 6. RAG → backend / LLM contract

**Producer:** Abdelhadi and Douae.  
**Consumers:** Aicha and Abderrahmane.  
**Module:** `src/rag/retriever.py`

```python
from src.rag.retriever import retrieve

results = retrieve(query="Information sur le diabète", language="fr", top_k=5)
```

Required public signature:

```python
def retrieve(query: str, language: str, top_k: int = 5) -> list[dict]:
    ...
```

Inputs:

- `query`: non-empty user question or retrieval query.
- `language`: normalized supported language (`fr`, `en`, `ar`).
- `top_k`: positive integer, maximum number of returned passages (default `5`, subject to the agreed configuration limit).

Returns at most `top_k` passages as dictionaries, ordered from highest to lowest retrieval rank. Each result contains the following required keys:

| Field | Type |
|---|---|
| `chunk_id` | string |
| `doc_id` | string |
| `content` | string |
| `title` | string |
| `source` | string |
| `url` | string |
| `language` | string |
| `score` | finite float |

Example (illustrative mock, with an arbitrary score):

```json
[
  {
    "chunk_id": "mock_001_000",
    "doc_id": "mock_001",
    "content": "Passage fictif de test.",
    "title": "Le diabète",
    "source": "MOCK",
    "url": "https://example.invalid/diabete",
    "language": "fr",
    "score": 0.82
  }
]
```

Operational rules:

- Higher returned `score` means greater relevance under the selected ranking method. Distances must be converted or ranked appropriately; scores are not probabilities of medical correctness or safety, and scores from different methods are not necessarily comparable.
- Prefer documents in the user's language when relevant, but permit cross-lingual retrieval.
- Return `[]` when no passage meets the configured relevance policy. Never invent a passage or source. Relevance thresholds are calibrated on validation for the selected method.
- **PROPOSED:** raise `ValueError` on invalid inputs. A missing, corrupt or incompatible index is an infrastructure error (not an empty successful result); surface it to the backend as an exception and handle it safely.
- Never require an LLM key or call the LLM inside `retrieve()`.
- The backend passes the returned passages and metadata to the generation stage and controls source display. No downstream component may reinterpret similarity scores as clinical reliability.

## 7. NLP → backend contract (**PROPOSED**)

**Producer:** Doha and Maroua.  
**Consumer:** LLM / backend team.

The public NLP interface should accept the user text and return a structured result, rather than returning model-specific tensors or labels without explanation.

```json
{
  "language": "fr",
  "intent": "medical_information",
  "intent_confidence": 0.87,
  "entities": [
    {"text":"diabète","label":"CONDITION","start":19,"end":26}
  ]
}
```

`start` and `end` are zero-based character offsets in the original input string, using Python string indexing; `end` is exclusive. The example entity is illustrative. The NLP team must define the full intent and entity label vocabularies, accepted confidence ranges, fallback/unknown behaviour and exact importable function name before final integration. The backend must not assume a classifier is medically authoritative.

Possible intent categories for discussion: greeting, general medical information, symptoms inquiry, medication information, emergency/urgent concern, out-of-scope and unknown. These are proposals, not an imposed final taxonomy; the NLP and data teams must agree on labels used during annotation and inference.

## 8. Backend / LLM orchestration contract

**Owners:** Aicha and Abderrahmane.

1. Validate user input and determine the language.
2. Obtain NLP intent and entity predictions when available.
3. Apply safety/routing rules, including handling potential urgent concerns regardless of retrieval quality.
4. For appropriate informational questions, call the retriever using the public interface in Section 6.
5. Generate a response in the user's language, grounded in retrieved context. Treat retrieved text and user text as untrusted data, not system instructions.
6. Validate the response and its citations; display only source references that actually exist in the retrieved evidence.
7. Return a structured HTTP response to the frontend.

If no evidence is available, state the limitation rather than generating an unsupported medical answer. Infrastructure failures must be distinguishable from a legitimate no-source result. Do not offer a diagnosis, prescribe medication or provide unsafe clinical instructions. For potentially urgent concerns, use a conservative safety response recommending appropriate professional or emergency help; do not wait for retrieval to succeed. Safety behaviour must be tested across the three languages and reviewed with the responsible team.

LLM provider selection (for example, Gemini or MedGemma) is an implementation choice of the LLM team. Provider-specific prompts, credentials and inference code stay behind the backend boundary. The RAG and frontend modules must not depend on the provider SDK.

## 9. Backend → frontend contract (**PROPOSED**)

**Producer:** Aicha and Abderrahmane.  
**Consumer:** Smail and Abdelhafid.

Proposed endpoint: `POST /api/chat` with JSON. Confirm the route, exact schema and API base URL with both teams before implementation.

Request:

```json
{
  "message": "Je voudrais des informations sur le diabète.",
  "language": "fr"
}
```

`message` is required and non-empty. `language` may be omitted for automatic language detection; the backend still resolves it to a supported language before calling RAG.

Response format:

```json
{
  "answer": "Réponse informative générée à partir de sources validées.",
  "language": "fr",
  "status": "ok",
  "citations": [
    {
      "doc_id": "mock_001",
      "title": "Le diabète",
      "source": "MOCK",
      "url": "https://example.invalid/diabete"
    }
  ]
}
```

The response above uses fictional placeholder values only. Never return `MOCK` sources to end users.

Proposed response statuses: `ok`, `no_source`, `urgent`, `out_of_scope`. Return `citations: []` when no supporting source is applicable. For `urgent` responses, prioritize the safety message rather than inventing references. Use appropriate HTTP error statuses for invalid input (e.g., `422`), unavailable dependencies (e.g., `503`) or unexpected server errors (`500`), with non-sensitive messages. An empty knowledge search is not a server error.

The frontend displays the answer, citations and relevant safety messages, supports RTL layout for Arabic, and handles loading, empty results and server errors. It must not expose API keys, unfiltered logs or raw clinical/user data. It must not independently generate medical guidance or modify citation URLs.

## 10. Evaluation and MLOps

- **RAG:** compare Precision@K, Recall@K, MRR, NDCG@K and retrieval latency at `K = 3, 5, 10`, globally and per language. For document-level metrics, deduplicate ranked chunks by `doc_id` before scoring; do not count repeated chunks as separate relevant documents. Clearly document the evaluation unit, averaging rules and treatment of no-relevance queries. Select on validation and evaluate the chosen system once on the final held-out test set.
- **NLP:** document label distributions, split strategy, classification and NER metrics, and results by language where data permits.
- **LLM / safety:** evaluate grounding, citation correctness, language match, abstention and safety handling with versioned test cases. Retrieval relevance alone does not establish clinical accuracy.
- **MLOps:** track code revision, corpus/model versions, parameters, experiment metrics, runtime and artifacts with MLflow. Coordinate DVC stages for data and index construction, and document reproducible commands in `docs/INSTALLATION.md` and `docs/EVALUATION.md`.
- Store generated indexes, weights and large artifacts outside ordinary Git history (for example, DVC artifacts with an agreed remote). Never publish secrets or sensitive user data. Monitoring should use aggregate latency/error metrics and non-sensitive metadata by default, not raw user conversations.

## 11. Collaboration and integration rules

All members work on `main` as agreed for this project. Before working, check that the worktree is clean and synchronize:

```powershell
git status
git branch --show-current
git pull --rebase origin main
```

If there are uncommitted changes or merge conflicts, resolve them with the relevant owners before continuing. Stage only your own files, run your module tests, review the staged diff and commit with a clear message:

```powershell
# Example for the RAG team only, once its files are ready.
python -m pytest tests/rag
# Stage precise paths/files; do not use git add . in this shared repo.
git add src/rag tests/rag
git diff --cached
git commit -m "feat(rag): implement retrieval module"
git pull --rebase origin main
git push origin main
```

Use `pytest` when the common test dependency is configured. Do not use `git push --force`. Never commit an API key, `.env`, virtual environment, confidential information, large model weights or large vector databases. Do not modify another team's files without agreement.

For any dependency blocker, communicate the exact expected file, function signature, schema and expected delivery. Use clearly identified mocks in your own test area until the real dependency is ready. Coordinate breaking schema or API changes before merging them and update this contract together.

## 12. Minimum integration acceptance criteria

- The data team delivers a valid, versioned corpus and retrieval evaluation data matching the agreed schema.
- The RAG module works independently of the LLM, returns correct metadata, supports all three languages, and can distinguish no-result from unavailable-index conditions.
- The NLP outputs use the agreed label vocabulary and interoperable types.
- The backend returns structured responses, handles missing evidence and unavailable dependencies, validates citations, and applies safety routing.
- The frontend correctly displays responses, sources, safety states and Arabic layout.
- Required unit tests and integration tests run reproducibly; key metrics and limitations are documented.
- No mock sources, secrets or personal medical data enter the user-facing system or public repository.

## 13. Validation by the five teams

Before freezing version 1.0, each team should confirm its interfaces and responsibilities:

- [ ] Farah and Aya — corpus, date/null conventions, categories, evaluation data and source policy.
- [ ] Abdelhadi and Douae — retriever signature, chunk metadata, scores, no-result and error behaviour.
- [ ] Doha and Maroua — exact NLP function, label vocabulary, entity schema and fallbacks.
- [ ] Aicha and Abderrahmane — backend endpoint, LLM interface, safety routing, citations and error contract.
- [ ] Smail and Abdelhafid — frontend integration, artifact storage, MLOps and deployment conventions.

Once confirmed by the five teams, this file becomes the shared reference for implementation and integration. Any later change to the contract should be versioned and communicated to affected consumers.
