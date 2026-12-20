# RAG backend integration

`src.chatbot.rag_adapter.retrieve_evidence(query, language, top_k=5,
max_top_k=10)` calls the public `src.rag.retriever.retrieve` interface.
Pass `settings.max_top_k` from the shared configuration in the pipeline.
The adapter validates passage metadata, IDs, finite scores and source URLs.
It accepts relevant passages in other supported languages.

An empty list means no evidence was returned. `RAGUnavailableError` means
the dependency failed. `RAGContractError` identifies invalid results and
is a subclass of `RAGUnavailableError`. The pipeline must handle these
cases separately and must not generate unsupported medical answers.

The retriever owns calibration. Its current implementation applies a
batch-level minimum evidence check. Individual scores in a returned batch
are not clinical confidence values. Confirm per-passage relevance policy
with the RAG team before production use. Prompt construction separately
limits context length. Emergency screening runs before retrieval.

A real run needs the RAG dependencies, the corpus, a compatible index and
a calibrated `selected_rag.json` at the location expected by the retriever.
The adapter never creates a substitute index or uses fictional sources.

Run offline tests:

    python -m unittest discover -s tests/chatbot -p "test_rag_adapter.py" -v

## Message for the RAG team

Abdo and Douae, the backend adapter now calls your public `retrieve`
signature and validates metadata. Please confirm the calibrated
`selected_rag.json` and index setup commands, and whether the evidence
threshold applies to each passage or only to the returned batch. Please
share a reproducible local retrieval test once the index is ready.
