# Intent annotation — provisional synthetic dataset

**Owners:** Farah and Aya (Data team).  
**Status:** v0.1.0, proposed taxonomy; Doha and Maroua's agreement and human review pending.

## Schema

The UTF-8 CSV has the agreed columns: id, text, language, intent, group_id.
Every ID is unique. The language codes are fr, en, ar. The synthetic origin and
review status are documented in intents_metadata.json for **every** row in this
release; do not mix other origins into it without tracking row-level provenance.

## Annotation policy (proposed)

| Label | Meaning |
| --- | --- |
| GREETING | Beginning, greeting, or conversational salutation. |
| DISEASE_INFO | General explanation or definition of a disease. |
| SYMPTOMS | Asking about the signs or manifestations of a condition. |
| CAUSES | Asking about possible causes or risk factors. |
| TREATMENT_INFO | General questions about approaches to care or treatment. |
| PREVENTION | Ways of preventing a condition or reducing its risk. |
| MEDICATION_INFO | General medicine information: uses, side effects, precautions, interactions, class or formulation. |
| EMERGENCY | Reports suggesting an immediate or potential urgent safety concern. |
| OUT_OF_SCOPE | Requests unrelated to the medical information assistant. |

Requests suggesting an emergency override other informational labels. A greeting
that contains a substantive medical question should take the substantive label.
The backend needs independent safety checks across all three languages: labels
are not medically authoritative. Personal diagnostic, prescription, mixed-intent,
unclear or ambiguous requests require a routing and annotation decision with
NLP/backend teams. This initial release does not resolve them.

## Origin and balance

All rows are synthetic (LLM-authored multilingual phrase banks and templates),
not patient records, not downloaded medical content, and not medical reference
answers. The generator has no network or external Python dependencies.

There are 2,700 rows: 100 per (intent, language), 300 per intent, and 900 per
language. Eight intent classes contain 25 concept groups with four variants per
language. GREETING contains ten conversational-situation groups with ten
variants per language. Thus the 900 translation triplets belong to 210 groups.

## Reproduce

From the repository root:

    python data/nlp/generate_intents.py
    python -m unittest discover -s tests/data -p "test_intents_dataset.py" -v

The generator writes the CSV and the metadata JSON deterministically, including
SHA-256. It refuses to overwrite an existing different file (e.g. an edited,
reviewed dataset). To compare a fresh generated version:

    python data/nlp/generate_intents.py --output-dir data/nlp/reproduced

Do not replace reviewed data without preserving it and recording a new version.

## Review and split

Read all three texts for each translation triplet and verify label, language,
naturalness, meaning, and potential ambiguity. A reviewer must resolve mistakes,
including exact and near-duplicate examples across different groups, and record
changes. Agreement between Data and NLP teams should be recorded before
declaring a release final.

Keep *all* variants of a group in the same split. Do not split rows randomly.
A grouped, label-stratified split may be selected after review; the ten greeting
groups are a particular limitation. Assess lexical template overlap and
generalization to unseen wording, including independent authoring for evaluation.
Synthetic variants and recurring templates can produce overly optimistic model
scores. Arabic is primarily Modern Standard Arabic; it is not a representative
Moroccan Darija corpus. Add reviewed, naturally authored examples if possible.

Do not reuse these generated examples as the system's independent final test set.
Do not use classification of these fictional examples as evidence of safe clinical
triage or diagnosis. No real patient information should be added.

Coordinate storage (including any DVC setup and ignore rules) with the MLOps team.
Do not force-add ignored datasets or alter shared Git files unilaterally.
