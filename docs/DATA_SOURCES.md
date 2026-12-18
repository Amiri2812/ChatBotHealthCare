# Registre des Sources de Données Médicales — ChatBotHealthCare (S1)

**Responsables :** Farah & Aya (ENSA Fès — ISDIA)
**Langues cibles :** Français (`fr`), Anglais (`en`), Arabe (`ar`)
**Dernière mise à jour :** 2026-12-18

## 1. Principes de sélection et confidentialité
- **Zéro donnée personnelle (PII) :** Aucun dossier patient, aucune donnée hospitalière brute.
- **Sources officielles uniquement :** Organismes publics de santé, organisations internationales et encyclopédies médicales publiques.
- **Formats privilégiés :** XML, JSON, CSV et PDF multi-sujets avant tout recours au HTML.
- **Traçabilité :** Chaque document extrait conservera `source`, `url`, `updated_at` (si disponible) et `retrieved_at`.

---

## 2. Sources retenues par langue

### Anglais (`en`)
| Source | Type / Format | URL officielle | Licence / Réutilisation | Usage prévu |
|---|---|---|---|---|
| **MedlinePlus Health Topics (XML)** | XML structuré (multi-maladies) | https://medlineplus.gov/xml.html | Domaine public (U.S. National Library of Medicine) — réutilisation autorisée avec citation | Corpus RAG principal (`en`) |
| **WHO Fact Sheets (EN)** | HTML / PDF | https://www.who.int/news-room/fact-sheets | Réutilisation académique/non commerciale avec mention de la source (OMS) | Maladies courantes, prévention, causes |
| **MedlinePlus Connect / API** | JSON / XML | https://medlineplus.gov/webservices.html | Domaine public (NLM) | Complément structuré si nécessaire |

### Français (`fr`)
| Source | Type / Format | URL officielle | Licence / Réutilisation | Usage prévu |
|---|---|---|---|---|
| **OMS — Aide-mémoire (FR)** | HTML / PDF | https://www.who.int/fr/news-room/fact-sheets | Réutilisation académique/non commerciale avec mention de la source (OMS) | Corpus RAG (`fr`) aligné avec `en`/`ar` |
| **Ameli — Santé (Assurance Maladie)** | HTML (fiches grand public) | https://www.ameli.fr/assure/sante | Information publique — vérifier les conditions d'utilisation ; pas de scraping agressif | Maladies courantes, symptômes, prévention |
| **Haute Autorité de Santé (HAS)** | PDF / Guides publics | https://www.has-sante.fr/ | Contenus publics — réutilisation avec citation de la source | Fiches synthétiques et recommandations |

### Arabe (`ar`)
| Source | Type / Format | URL officielle | Licence / Réutilisation | Usage prévu |
|---|---|---|---|---|
| **OMS — صحائف الوقائع (AR)** | HTML / PDF | https://www.who.int/ar/news-room/fact-sheets | Réutilisation académique/non commerciale avec mention de la source (OMS) | Corpus RAG principal (`ar`) aligné avec `en`/`fr` |
| **MedlinePlus en espagnol/autres (note)** | — | — | Non disponible en arabe | — |
| **Guides publics OMS Méditerranée orientale (EMRO)** | PDF / HTML | https://www.emro.who.int/ar/ | Réutilisation académique avec mention de la source | Complément multilingue en arabe |

---

## 3. Avantage stratégique pour le projet
Les **Aide-mémoire de l'OMS (`fact-sheets`)** couvrent les mêmes maladies (diabète, hypertension, asthme, grippe, maladies cardiovasculaires, etc.) dans les **trois langues (`fr`, `en`, `ar`)**. Cela permet :
1. Un corpus RAG équilibré entre les 3 langues.
2. Une création beaucoup plus propre de `group_id` pour l'évaluation multilingue sans *data leakage*.

---

## 4. Limites connues et éthique
- Le chatbot fournit uniquement de l'**information médicale générale** et ne remplace pas un diagnostic ni une prescription médicale.
- Les informations thérapeutiques et médicamenteuses varient selon les pays et évoluent dans le temps (`updated_at` sera suivi dès que disponible).