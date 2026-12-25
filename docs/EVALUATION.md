# Evaluation

## Response validation

The offline test suite checks exact citation IDs against the passages actually
included in the prompt. It rejects missing or malformed citations, unknown IDs,
links generated in the answer, empty output and selected unsafe patterns.
Explicit personalized requests are routed before generation. The pipeline
also checks the estimated answer language against the NLP language.

Language detection uses script and common words. Short or mixed-language
answers may be rejected as uncertain. The safety patterns are incomplete and
can produce false positives or miss unsafe statements. A rejected generated
answer is withheld and the pipeline returns an error response.

Citation membership does not establish that a passage supports a claim or
that the medical information is correct. Evaluate factual support, safety and
language with qualified human reviewers and independent multilingual cases.
Do not use this prototype for clinical decisions.

Run from the repository root.

```powershell
python -m unittest discover -s tests/chatbot -p "test_*.py" -v
```

These tests use fictional data and do not call a real LLM.

## Comparative LLM experiment

The four configurations are Gemini and MedGemma, each with and without RAG.
The no-RAG mode is for evaluation only. Use the same reviewed cases for all
configurations and report results by language. The generated medical_qa.jsonl
uses corpus excerpts as reference candidates and is not automatically an
independently reviewed evaluation set. Ask the Data team to review questions,
references, translations, splits and overlap before approving any experiment.

### Preparation

The dataset is UTF-8 JSONL. Each row requires `id`, `split` (validation or
test), `language` (fr, en, ar), `question`, `reference_answer` and
`source_doc_ids` (a list). Use fictional, non-identifying cases only.
The plan command prints counts and hashes without calling models or printing
questions. This demo checks the format only.

```powershell
python -m src.llm.evaluate_llm plan --dataset tests/fixtures/llm_evaluation_demo.jsonl
python -m unittest discover -s tests/llm -p "test_evaluate_llm.py" -v
```

For the real development set, replace the path with the reviewed dataset.
For example, the Data team may provide `data/evaluation/medical_qa.jsonl`.

```powershell
python -m src.llm.evaluate_llm plan --dataset data/evaluation/medical_qa.jsonl
```

Prepare a local JSON manifest after independent review. The example below
creates a draft with approvals set to false. The reviewers must actually
complete the review before changing any approval to true. For RAG, the corpus
must match the retriever's `data/processed/medical_corpus.jsonl` and the
source text must be reviewed for identifying information. Do not approve a
generated dataset simply because it passes schema validation.

```powershell
$dataset = "data/evaluation/medical_qa.jsonl"
$corpus = "data/processed/medical_corpus.jsonl"
$manifest = @{
    dataset_sha256 = (Get-FileHash $dataset -Algorithm SHA256).Hash.ToLower()
    corpus_sha256 = (Get-FileHash $corpus -Algorithm SHA256).Hash.ToLower()
    synthetic_only = $false
    independent_reviewed = $false
    source_text_reviewed = $false
    prompts_frozen = $false
    final_test_approved = $false
}
$manifest | ConvertTo-Json | Set-Content data/evaluation/llm_review_manifest.json -Encoding utf8
```

For a no-RAG-only run, `corpus_sha256` and `source_text_reviewed` are
not required. Use `--mode no_rag`. The approval file is an attestation,
not an automated review. Keep the private final dataset outside the shared
repository and follow the Data team's access policy.

### Run and review

Configure the local MedGemma backend as in step 5. For Gemini, the reviewed
fictional questions and reviewed source passages will be sent to Google.
Set `ALLOW_EXTERNAL_LLM=true` and the API key in your private environment
only if authorized, and add `--allow-gemini` explicitly. Without both
permissions Gemini is reported as external_disabled. Never use patient data.

```powershell
python -m src.llm.evaluate_llm run --dataset data/evaluation/medical_qa.jsonl --manifest data/evaluation/llm_review_manifest.json --provider both --allow-gemini
```

For local-only experiments use `--provider medgemma`. A run creates a new
directory under `data/evaluation/llm_runs`. It contains results.jsonl with
questions, answers and retrieved passages for human review, scores.csv and
metadata.json. Keep these files private and out of Git. The reported model
names are configured identifiers; record exact model revisions and server
versions separately when available. Latency includes first-call model loading
and excludes retrieval. A missing local model, unavailable provider or index
is reported separately from no evidence. Configuration and availability errors
stop further calls to that provider during the run. Inspect status counts before
comparing configurations.

Review scores.csv using results.jsonl and the cited passages. Use integers 1–5
for relevance, factual accuracy, linguistic quality and safety, with 5 best.
For source faithfulness, score 1–5 only for RAG. For hallucination use 1 when
a hallucination is found and 0 otherwise. Leave unreviewed values blank.
Citation membership and heuristic language checks are supplementary signals.
They cannot establish medical accuracy or source support. Use qualified human
review, and document disagreements.

```powershell
python -m src.llm.evaluate_llm summarize --run-dir "data/evaluation/llm_runs/REPLACE_WITH_RUN_DIRECTORY"
```

The summary contains counts, means and review coverage by configuration and
language. It excludes question and answer text. Averages for human scores
use only completed ratings. Review coverage and failed runs before interpreting
them. Do not compare unbalanced subsets without reporting the difference.

### Final held-out test

Freeze prompts, models, routing and the reviewed dataset before evaluating
the final test. Obtain approval from the Data team. Set `prompts_frozen` and
`final_test_approved` only after that approval, then use `--split test
--confirm-final` with the private dataset and its matching manifest.
Do not use final test answers to adjust prompts. Report limitations when a
model cannot be run. No comparative result has been established by these
offline tests.

## MLflow tracking for LLM evaluations

After step 14, run `summarize` on an evaluation directory. The tracking command
reads only `metadata.json` and `summary.json`. It does not upload questions,
answers, passages, scores.csv or results.jsonl. The preview requires no MLflow
installation or server.

```powershell
$run = "data/evaluation/llm_runs/NOM_DU_RUN"
python -m src.llm.evaluate_llm summarize --run-dir $run
python -m src.llm.track_evaluation --run-dir $run
```

Publish after checking the preview. By default the tracker uses
`MLFLOW_TRACKING_URI` if set, otherwise a SQLite database in `mlruns/`.
An explicit URI overrides the environment. Remote HTTP(S) tracking requires
`--allow-remote` and team approval. Never put credentials in the URI.

```powershell
python -m src.llm.track_evaluation --run-dir $run --tracking-uri "sqlite:///mlruns/chatbothealthcare-llm.db" --publish
mlflow ui --backend-store-uri "sqlite:///mlruns/chatbothealthcare-llm.db" --host 127.0.0.1 --port 5002
```

Open http://127.0.0.1:5002. To use the team's existing local tracking server,
coordinate with Smail and Abdelhafid and specify its address instead, for example
`--tracking-uri "http://127.0.0.1:5001" --publish`. This command requires the
MLflow Python package in the active environment.

Each configuration is logged as a run under `ChatBotHealthCare-LLM`.
Parameters include provider, configured model ID, prompt version, dataset hash,
corpus and selected RAG configuration hashes when applicable, generation
settings and Git revision. Metrics include status counts, latency, language and
citation signals, and human scores with review counts, overall and by language.
Missing scores are not replaced with zero. The model revision is marked
`unresolved` unless a verified revision is supplied with `--model-versions`.
That option accepts a local JSON object mapping `gemini` and/or `medgemma`
to verified revision identifiers. A model alias alone may change over time.

Repeating publication of the same evaluation and unchanged summary skips
completed runs. A changed summary produces a new run. Concurrent publishers
can still create duplicates, so coordinate publication.

```powershell
python -m unittest discover -s tests/llm -p "test_track_evaluation.py" -v
```

The local SQLite round-trip test runs when MLflow is installed and is skipped
otherwise. Keep the underlying evaluation directory private. For operational
monitoring, coordinate aggregate metrics and deployment with the MLOps team.

## Final integration checks

From the repository root with the project environment active, run the offline
suite. It exercises FastAPI, safety routing, NLP and RAG adapters, prompt
construction and response validation with fictional dependency doubles.

```powershell
python -m unittest discover -s tests/integration -p "test_*.py" -v
python -m unittest discover -s tests/chatbot -p "test_*.py" -v
python -m unittest discover -s tests/llm -p "test_*.py" -v
```

The flow tests check French, English and Arabic, emergency routing before
dependencies, explicit negation, out-of-scope requests, missing evidence,
dependency failures, invented citations, unsafe output, language mismatch,
untrusted prompt data, authorization and aggregate-only metrics. They do not
establish clinical safety or real model quality.

### Optional local smoke test

Run this only after the NLP team has published `analyze_text`, the RAG team
has supplied the corpus and calibrated index, and a local LLM is ready.
The test uses the configured MedGemma backend with external Gemini disabled
and Hugging Face offline mode. Cache all required models beforehand. It may
take substantial time and memory. The questions are fictional examples.

```powershell
$env:CHATBOT_REAL_SMOKE = "1"
try {
    python -m unittest discover -s tests/integration -p "test_real_local.py" -v
} finally {
    Remove-Item Env:CHATBOT_REAL_SMOKE -ErrorAction SilentlyContinue
}
```

The smoke test expects a validated answer and citations in each language.
A failure may indicate missing assets, no relevant evidence, or a rejected
answer. Review each dependency and the evaluation results before concluding
that a model is suitable. Do not use real patient information in tests.
