# Medical NER — provisional synthetic dataset

**Owners:** Farah and Aya (Data team).

**Status:** v0.1.0, proposed taxonomy; human review and NLP team agreement pending.

## Format

UTF-8 JSON Lines, one record per line. Record fields: `id`, `text`,
`language` (fr/en/ar), `group_id`, and `entities`. Each entity has exactly
`text`, `label`, `start`, and `end`.

Offsets are zero-based Python Unicode code-point indices, start inclusive,
end exclusive, over the exact original text. The source strings are NFC
before rendering. Do not normalize or reorder the stored text after
annotation. For every span, `text[start:end] == entity["text"]`. This is NOT
UTF-8 byte indexing or JavaScript UTF-16 indexing.

## Proposed annotation policy

| Label | Annotate |
| --- | --- |
| DISEASE | Named condition, including indispensable qualifiers (type 2 diabetes). |
| SYMPTOM | Named symptom or sign; prefer the complete expression (shortness of breath). |
| MEDICATION | Mentioned medicine name, not its generic surrounding words. |
| BODY_PART | Explicit anatomical term outside a longer annotated symptom/disease span. |

Use the longest appropriate medical mention, with nonoverlapping spans.
Exclude surrounding punctuation and French/English determiners/possessives.
For example, annotate "genou" rather than "du genou". In Arabic, include the
definite article when present in the actual surface ("الركبة"), but exclude
external conjunctions and prepositions when separable. Where Arabic clitic
contraction or morphology makes the boundary unclear, discuss the gold
convention with the NLP team rather than guessing.

Annotate negated or hypothetical mentions too; this schema does not annotate
negation status. Repeated names get separate position spans. Descriptions
without a specific medical entity have an empty entities array. Do not
invent diagnoses or entities absent from the text.

The NER model does not establish clinical validity. The backend's safety
decisions must not depend solely on extracted entities.

## Origin and balance

All examples in this release are synthetic (LLM-authored multilingual phrase
banks with explicitly annotated slots), not patient records and not medical
reference answers. The accompanying metadata identifies the origin and
pending review for the complete release. If examples from another origin
are added later, track provenance at record level.

| Scenario | FR | EN | AR | Total |
| --- | ---: | ---: | ---: | ---: |
| Disease | 100 | 100 | 100 | 300 |
| Medication | 100 | 100 | 100 | 300 |
| Symptom + body part | 100 | 100 | 100 | 300 |
| Disease + symptom | 75 | 75 | 75 | 225 |
| Medication + symptom | 75 | 75 | 75 | 225 |
| No medical entity | 50 | 50 | 50 | 150 |
| Total | 500 | 500 | 500 | 1500 |

There are 100 groups, with five multilingual variants (15 records) each.
The 2,232 annotated spans comprise 576 disease, 576 medication, 780 symptom,
and 300 body-part spans. All label counts are equal across the three
languages; counts differ between labels because examples can have multiple
entities or none.

## Reproduction

From the project root, using Python 3.11:

    python data/nlp/generate_entities.py
    python -m unittest discover -s tests/data -p "test_entities_dataset.py" -v

No third-party dependencies are required. The generator inserts explicitly
annotated terms and computes offsets during rendering, not by guessing
mentions after generation. It verifies uniqueness and balance, writes UTF-8
JSONL and metadata containing SHA-256, and refuses to overwrite differing
existing content.

To create a new copy for comparison instead of overwriting reviewed data:

    python data/nlp/generate_entities.py --output-dir data/nlp/ner_reproduced

## Quality, review, and group splits

The tests check structure, exact spans, group consistency, reproducibility,
and language/label counts. They do not prove annotation completeness,
translation quality, naturalness, or clinical correctness. Review all three
languages, including entity boundaries, negations, repeated names, and
empty-entity examples. Record disagreements and revisions; preserve reviewed
versions before rerunning the generator.

This is a limited synthetic baseline: its recurring templates and entity
combinations may make machine-learning metrics overly optimistic. Some
wordings may be awkward, and the symptom/body examples systematically pair
those labels. Arabic is predominantly Modern Standard Arabic, not a
representative Darija corpus. Add independently authored examples with
unseen surface forms and varied entity combinations during review.

All translations and wording variants in a group must remain in the same
split. Split by group, not row. Also check for near-duplicates across groups
and across intent/NER/evaluation datasets as appropriate. The independent
final test set must not be drawn from these generated templates. Agree with
the NLP team on tokenization/span-to-token conversion and evaluation policy.

Coordinate DVC and shared ignore rules with the MLOps team. The generated
JSONL and metadata may remain local until a versioning policy is agreed;
track the generator, guide, and tests separately.
