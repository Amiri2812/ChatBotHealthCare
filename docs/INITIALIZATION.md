# Shared initialization

## Repository state

The main branch already contains the five teams' directories and module
placeholders. Keep the ownership map in docs/CONTRACT.md. This increment adds
shared interface types, a provider protocol and isolated test fixtures. It does
not implement the NLP, RAG, generation or API services.

## Interfaces

The data and retrieval records follow sections 4 and 6 of CONTRACT.md.
TypedDict describes Python shapes; it does not validate data at runtime.

- Data: data/processed/medical_corpus.jsonl, UTF-8, one document per line.
- Evaluation: data/evaluation/retrieval_test.jsonl, with validation and test splits.
- RAG: src.rag.retriever.retrieve(query: str, language: str, top_k: int = 5) -> list[dict].
- NLP, proposed: src.nlp.pipeline.analyze_text(text: str) -> dict.
  Return language, intent, intent_confidence and entities. Each entity has
  text, label, start and end offsets in the original text. Original and
  normalized text are optional in the shared type. Confirm the final label
  vocabulary and confidence field with the NLP team.
- LLM, proposed: LLMClient.generate(*, system_prompt: str, user_prompt: str) -> str.
  Implementations and provider errors will be developed by the LLM team.
- API, proposed: POST /api/chat takes message and session_id, with optional
  language. The response contains session_id, answer, language, intent, sources,
  status, model and response_time_ms. See src/common/schemas.py.

The API proposal follows the requested status names answered, emergency,
insufficient_evidence, out_of_scope and error. Section 9 of CONTRACT.md uses
ok, urgent, no_source and citations. Confirm the status and sources/citations
mapping with the frontend team before implementation. Proposed history routes
are GET and DELETE /api/history/{session_id}, plus GET /api/health and
GET /api/metrics. Agree on authentication and session ownership before
exposing history or metrics. The original contract remains unchanged pending
team validation.

## Test fixtures

tests/fixtures/shared_contract.json contains fictional examples for all three
languages. tests/fixtures/mock_services.py supplies deterministic test doubles
for the proposed NLP and retrieval signatures. These are test-only, do not
perform real inference, and must never be imported into production or indexed
as medical evidence. The sample retrieval queries are not an evaluation set.

Run from the repository root with Python 3.11:

    python -m unittest discover -s tests/integration -p "test_*.py" -v

## Coordination

- Farah and Aya: confirm corpus schema, date conventions, categories, source
  permissions and evaluation splits.
- Abdelhadi and Douae: confirm retrieve signature, score meaning and error
  behavior for unavailable indexes.
- Doha and Maroua: confirm analyze_text signature, labels, offsets, confidence
  and unknown-intent behavior.
- Aicha and Abderrahmane: confirm LLM protocol, safety routing and API schema.
- Smail and Abdelhafid: confirm API statuses, response fields, authentication,
  environment and deployment conventions.

Python 3.11 is proposed in the contract. Coordinate changes to shared dependency
and configuration files before committing them. No secrets or real patient data
belong in fixtures.
