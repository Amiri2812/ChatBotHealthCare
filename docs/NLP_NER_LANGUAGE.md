# NLP module: language detection and medical NER

Owner: Doha. Files: `src/nlp/language_detection.py`, `src/nlp/medical_ner.py`,
`src/nlp/medical_lexicon.json`, `src/training/train_ner.py`,
`tests/nlp/test_language_detection.py`, `tests/nlp/test_medical_ner.py`.
Both are called by `src/nlp/pipeline.py` (`analyze_text`).

## 1. Language detection

`detect_language(text) -> "fr" | "en" | "ar" | "unknown"` and
`detect_language_details(text) -> {"language", "mixed", "scores", "method"}`.

How it works:
1. Count letters by script. If at least 50% are Arabic letters, the language is `ar`.
2. Otherwise score French against English with function words, common medical words,
   French elisions (`j'`, `l'`, `qu'`), English contractions (`n't`, `'s`, `'ll`) and
   French accents. The higher score wins.
3. If the rules find no evidence (tie, usually very short text), Lingua is used as a
   fallback when installed (`pip install lingua-language-detector`), restricted to
   fr/en/ar. Without Lingua the result is `unknown`.
4. `mixed` is `true` when both scripts each make up at least 20% of the letters. The
   dominant script decides the language.

Evaluation (4,200 texts from `intents.csv` and `entities.jsonl`, plus 30 short texts):

| Method | Accuracy, datasets | Accuracy, 30 short texts | Time per text |
|---|---|---|---|
| Rules + Lingua fallback | 100% | 100% | about 0.03 ms |
| Lingua alone | 99.7% | 100% | about 0.08 ms |

Limits: some English words were added to the rules after seeing errors on these
datasets, so the 100% is optimistic. The datasets are synthetic and repetitive. The 30
short texts were written by the author. Texts without letters return `unknown`.
`analyze_text` replaces `unknown` with `fr` (flagged `language_confident: false`)
because the backend only accepts fr, en or ar.

## 2. Medical NER (dictionary baseline)

`extract_entities(text) -> list[{"text", "label", "start", "end"}]`.

- Labels: `DISEASE`, `SYMPTOM`, `MEDICATION`, `BODY_PART`.
- Offsets refer to the original string: `start` inclusive, `end` exclusive, and
  `text[start:end] == entity["text"]`. The backend checks this, so the NER must always
  receive the original text, never the normalized one.
- Matching is case-insensitive, longest match first, non-overlapping, and a term must
  not be glued to other letters (`head` does not match inside `headache`).
- Negated mentions are still annotated, following the data team's annotation policy.
- The lexicon `src/nlp/medical_lexicon.json` is built by `python src/training/train_ner.py`
  from `data/nlp/entities.jsonl` (about 225 terms in fr, en and ar).
- If the lexicon file is missing, `MedicalNERUnavailableError` is raised. `analyze_text`
  catches it, returns no entities and adds the warning `ner_unavailable`.

### Evaluation protocol

Entity-level exact match (same start, end and label). Split by `group_id`, 80/10/10,
stratified by scenario, seed 42, so translations and paraphrases never cross sets.
The lexicon used for the test numbers is built from the training groups only.

Test results (192 gold entities):

| Scope | Precision | Recall | F1 |
|---|---|---|---|
| All | 1.00 | 0.42 | 0.59 |
| French | 1.00 | 0.44 | 0.61 |
| English | 1.00 | 0.44 | 0.61 |
| Arabic | 1.00 | 0.39 | 0.56 |
| DISEASE | 1.00 | 0.38 | 0.55 |
| SYMPTOM | 1.00 | 0.50 | 0.67 |
| MEDICATION | 1.00 | 0.62 | 0.77 |
| BODY_PART | 0.00 | 0.00 | 0.00 |

An extra experiment removes 25% of the terms of each (language, label) from the
lexicon: recall on those unseen terms is 0.0, by construction.

### Limits

- A dictionary only finds words it already knows. Precision is 1.0 because it only
  returns exact matches, not because it is a strong model.
- `BODY_PART` is 0 on test because each body part appears in one group of the dataset.
- The dataset is synthetic with about 20 distinct terms per label and language
  (human review pending), so these scores do not predict real-world performance.
- Arabic clitic prefixes are not handled: a term preceded by an attached prefix is not
  matched (for example "بالسكري" does not match "السكري").
- Text is matched as given: text not in Unicode NFC form can miss accented terms.
- No trained model yet. A multilingual Transformer needs more varied annotated data
  (more distinct terms, more `BODY_PART`) before its scores mean anything.

## 3. Pipeline contract (`analyze_text`)

Returns `original_text`, `normalized_text`, `language`, `language_confident`, `intent`,
`intent_confidence`, `confidence` (same value), `entities`, `warnings`.
Intent classification uses the preprocessed text, the NER uses the original text.
The intent model is not stored in Git: run `python data/nlp/generate_intents.py` then
`python -m src.training.train_intent`. The intent classifier alone is not a sufficient
safety mechanism for emergencies.

## 4. Commands

```
python data/nlp/generate_entities.py
python src/training/train_ner.py
python -m pytest tests/nlp -v
```
