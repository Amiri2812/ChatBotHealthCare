# Module RAG — Abdelhadi Amiri & Douae Chaibi

Module indépendant du LLM : segmentation avec le tokenizer du modèle, TF-IDF et BM25,
embeddings multilingues E5-small et BGE-M3 (dense), ChromaDB persistant et fusion RRF.
Le modèle de langue et le backend restent sous la responsabilité des autres binômes.

## Installation et données (PowerShell, depuis la racine du dépôt)

Utiliser l'environnement Python du projet (3.11 recommandé). Ne pas modifier le
requirements.txt partagé sans coordination.

```powershell
python -m pip install pandas numpy transformers sentence-transformers sentencepiece chromadb rank-bm25 scikit-learn mlflow matplotlib ipykernel pytest
Test-Path data/processed/medical_corpus.jsonl
python data/evaluation/generate_eval_datasets.py
python -m pytest tests/rag -q
```

Si le corpus n'existe pas, le générer selon les instructions de Farah et Aya ; ne
pas créer de corpus fictif à la place. Le générateur actuel produit `id`,
`expected_doc_ids`, `has_answer` et `split`. Le script RAG accepte également
le contrat `query_id` / `relevant_doc_ids` et vérifie les identifiants du corpus.

## Exécuter l'expérience finale

```powershell
python -m src.rag.run_experiments
```

En cas de mémoire limitée :

```powershell
python -m src.rag.run_experiments --device cpu --batch-size 4
```

Les deux modèles sont téléchargés lors du premier usage (BGE-M3 est plus lourd).
La grille comporte 2 modèles × 4 stratégies/tailles de chunks × 5 méthodes × 3 K = 120
configurations sur validation. La taille de chunk inclut les tokens réservés ;
512 n'est pas 512 tokens de contenu pour E5. Tous les index construits sont
locaux et réutilisables tant que le hash du corpus et l'identité concordent.
L'expérience peut être longue ; ne pas interrompre l'indexation par une autre
construction concurrente.

Le script sélectionne après calibration sur validation uniquement. Pour chaque
configuration, le seuil est calibré par exactitude équilibrée sur la présence
d'au moins un document pertinent ; les cas hors périmètre et les recherches sans
document pertinent sont des cas non supportés. Les configurations impossibles
à calibrer sont conservées dans les résultats bruts, mais non sélectionnables.
Le score de sélection est la moyenne de NDCG@K sur questions answerable et
du taux de rejet des questions hors périmètre, après calibration.
Départage par NDCG, recall, MRR, precision, K plus petit puis latence.
Le test final ne sert jamais à choisir le modèle ni le seuil.

Mesures documentaires : déduplication par doc_id dans les K chunks retournés.
Precision@K = nombre de documents pertinents distincts / K ; Recall@K =
nombre de documents pertinents distincts / nombre de documents pertinents attendus.
MRR et NDCG utilisent les rangs après déduplication. Les requêtes hors périmètre
ne contribuent pas aux métriques de pertinence, mais au taux de rejet ;
la latence inclut la recherche (pas le chargement initial du modèle/index).
Les moyennes globales portent sur les requêtes, et les métriques sont aussi
calculées par langue. Les valeurs manquantes sont laissées vides, pas remplacées
par de faux zéros. Le petit benchmark ne permet pas de conclure à une fiabilité
médicale ; il faut renforcer la validation et les annotations cross-lingues.

## Livrables générés automatiquement

- artifacts/vectorstore/selected_rag.json : méthode, modèle, chunking, K,
  seuil et version du corpus ; requis par retrieve().
- artifacts/vectorstore/evaluation/validation_raw_summary.csv : toutes les
  configurations brutes.
- artifacts/vectorstore/evaluation/validation_summary.csv : configurations calibrées.
- artifacts/vectorstore/evaluation/validation_ranking.csv : classement de validation.
- artifacts/vectorstore/evaluation/test_summary.csv : évaluation finale du seul gagnant.
- artifacts/vectorstore/evaluation/run_metadata.json : métadonnées du run, hashes,
  révision Git, dimensions, versions résolues lorsque disponibles, durées.
- artifacts/vectorstore/evaluation/selected_rag.json : configuration évaluée.
- artifacts/vectorstore/mlflow_rag/tracking.db et runs/ : expériences MLflow.
- collections ChromaDB dans artifacts/vectorstore/.

Le notebook notebooks/03_rag_experiments.ipynb lit les résultats de cette
commande (il ne relance pas le test final). Exécuter toutes ses cellules pour
afficher l'analyse documentaire, les comparaisons et les scores réels.

```powershell
mlflow server --backend-store-uri sqlite:///artifacts/vectorstore/mlflow_rag/tracking.db --host 127.0.0.1 --port 5000
```

## Intégration backend

```python
from src.rag.retriever import retrieve
passages = retrieve("Informations sur le diabète", "fr", top_k=5)
```

Chaque résultat contient chunk_id, doc_id, content, title, source, url,
language, score. Le nombre renvoyé est au plus min(top_k demandé, K calibré).
Une liste vide indique l'absence d'évidence suffisante ; un problème
d'installation/index/configuration lève une exception, que le backend
doit traiter séparément.

Le score TF-IDF est un cosinus lexical ; BM25 est un score lexical non borné ;
le score sémantique est un cosinus dense avec un bonus de langue de 0,02 ;
le score hybride est un score RRF. Ils ne sont pas comparables entre méthodes
et ne sont pas des probabilités médicales. Le seuil est un contrôle **par lot
retourné**, sur le maximum de score lexical (TF-IDF/BM25) ou de similarité
cosinus dense brute (sémantique/hybride). Un score RRF n'est pas utilisé comme
seuil. Une requête demandant moins de K résultats utilise la même liste
calibrée tronquée et un contrôle conservateur sur le lot tronqué. Ce seuil
ne garantit pas que chaque passage est cliniquement pertinent.

```powershell
python -m src.rag.smoke
```

Ce test sollicite l'adaptateur src/chatbot/rag_adapter.py pour FR/EN/AR et un
exemple hors périmètre. Il n'évalue pas la qualité médicale. Le test cross-lingue
unitaire avec embeddings fictifs ne prouve pas la qualité cross-lingue réelle.

## Reconstitution de l'index sélectionné sans refaire toutes les expériences

Après avoir récupéré la configuration calibrée et le corpus exact (DVC ou
transfert convenu), depuis la racine :

```powershell
$c = Get-Content artifacts/vectorstore/selected_rag.json -Raw | ConvertFrom-Json
python -m src.rag.vectorstore --model $c.model_name --chunk-size $c.chunk_size --overlap $c.overlap --strategy $c.strategy
python -m src.rag.smoke
```

Lexical seul : le runtime recalcule l'index lexical à partir du corpus ;
la reconstruction Chroma reste utile pour reproduire les expériences.
Redémarrer le processus backend après changement de corpus/configuration
(car le retriever est mis en cache). Un hash différent impose une nouvelle
évaluation/calibration ; ne pas simplement remplacer le hash.

## Git et DVC

Seuls les fichiers de code, tests et notebook sont commités. Ne pas forcer
l'ajout des fichiers ignorés. Le binôme MLOps prend en charge les règles DVC ;
lui communiquer le corpus, retrieval_test.jsonl, la commande d’expérimentation
et les sorties ci-dessus. Référencer selected_rag.json séparément ou avec
l'index selon les règles de propriété des étapes DVC, pour le déploiement.
Ne pas faire dépendre une étape DVC d'une sortie qu'elle réécrit également.
Ne transmettre ni données privées ni poids de modèles via Git.

```powershell
git add src/rag/run_experiments.py src/rag/retriever.py src/rag/smoke.py src/rag/README.md notebooks/03_rag_experiments.ipynb tests/rag/test_rag_evaluation.py
git diff --cached --name-only
git commit -m "feat(rag): add multilingual retrieval experiments"
git pull --rebase origin main
git push origin main
```

Ne pas utiliser git add . ni git push --force.
