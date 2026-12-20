# Medical Data Sources — ChatBotHealthCare

## Owners

- Farah
- Aya

## Project scope

Academic multilingual healthcare information assistant.

Supported languages: French (fr), English (en), Arabic (ar).

## 1. MedlinePlus

- Publisher: National Library of Medicine (NLM)
- Format: XML
- Target language: en
- Source: https://medlineplus.gov/xml.html
- Reuse policy:
  https://medlineplus.gov/about/using/usingcontent/
- Rights: public domain health topic summaries only
- Status: collected

The XML snapshot contains English and Spanish topics.
Only English topics will be extracted.

Copyrighted encyclopedia articles, drug monographs
and third-party content must be excluded.

## 2. CDC Stacks

- Publisher: Centers for Disease Control and Prevention
- Format: PDF
- Target languages: fr, ar
- Rights: Public Domain according to selected notices
- Reuse policy:
  https://www.cdc.gov/other/agencymaterials.html
- Status: collected

### French documents

| Topic | Source URL |
|---|---|
| Asthma | https://stacks.cdc.gov/view/cdc/142067 |
| Hepatitis B | https://stacks.cdc.gov/view/cdc/82548 |
| Influenza vaccine | https://stacks.cdc.gov/view/cdc/120364 |

### Arabic documents

| Topic | Source URL |
|---|---|
| Asthma | https://stacks.cdc.gov/view/cdc/142059 |
| Hepatitis B | https://stacks.cdc.gov/view/cdc/82549 |
| Influenza vaccine | https://stacks.cdc.gov/view/cdc/110080 |

Historical documents must be reviewed for medical
currency before inclusion in the final corpus.

## 3. Additional candidate sources

### World Health Organization (WHO)

- Languages: fr, en, ar
- Format: HTML (fact sheets)
- Source definition: `DEFAULT_SOURCES` in `src/data/collect.py`
- Manifest: `data/raw/manifest.json`
- Policy: https://www.who.int/about/policies/publishing/copyright
- Status: collected (approved for academic non-commercial use with attribution)

Includes 9 fact sheets (diabetes, hypertension, asthma) in French, English and Arabic.

### Haute Autorite de Sante (HAS)

- Language: fr
- Policy:
  https://www.has-sante.fr/jcms/c_518191/fr/mentions-legales
- Status: pending document-level review

Preserve the original meaning, attribution and
update dates. Exclude unauthorized third-party content.

### Ameli

- Language: fr
- Status: excluded without appropriate authorization

## 4. Collection pilot

| Language | Raw files |
|---|---:|
| English | 1 XML |
| French | 3 PDF |
| Arabic | 3 PDF |
| Total | 7 |

Retrieval date: 2026-12-18.

The number of raw files is different from the final
number of extracted medical documents.

## 5. Reproducibility

Collection script:

src/data/collect.py

Generated manifest:

data/processed/collection_manifest.jsonl

The manifest records source URLs, language, rights,
retrieval dates, file sizes and SHA-256 checksums.

Collection is idempotent and rejects checksum
mismatches or incompatible manifest changes.

DVC versioning will be coordinated with the MLOps team.

## 6. Privacy and safety

- No patient records or personal identifiers.
- No fabricated medical sources or metadata.
- No personalized diagnoses or prescriptions.
- Review medical currency and geographic relevance.
- Preserve original medical meaning during extraction.