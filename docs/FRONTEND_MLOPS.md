# Frontend et MLOps

Toutes les commandes se lancent à la racine du projet, avec Python 3.11 et l'environnement virtuel activé (`source .venv/bin/activate` sur macOS/Linux).

## Jeton des métriques

Le backend et le tableau de bord doivent partager le même jeton (32 caractères minimum). Il se crée une seule fois, hors du dépôt :

```bash
openssl rand -hex 32 > ~/.chat_metrics_token
export CHAT_METRICS_TOKEN=$(cat ~/.chat_metrics_token)   # dans chaque terminal concerné
```

## Lancement local

Un terminal par programme :

```bash
python -m uvicorn app.main:app --port 8000
python -m streamlit run frontend/app.py
python -m streamlit run src/monitoring/dashboard.py --server.port 8502
```

Sans corpus, index RAG, module NLP ni LLM, utiliser le backend de démonstration (données fictives) :

```bash
python -m uvicorn tests.frontend.demo_backend:app --port 8000
```

| Message de test | Résultat attendu |
|---|---|
| `Information fictive de démonstration` | réponse avec une source |
| `Je n'arrive plus à respirer` | alerte d'urgence |
| `Autre question fictive` | aucune source suffisante |

## Docker

```bash
# Vrai backend
docker compose up --build
# Démonstration
docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build
```

| Service | Adresse |
|---|---|
| Chatbot | http://localhost:8501 |
| Tableau de bord | http://localhost:8502 |
| MLflow | http://localhost:5001 |

## MLflow

```bash
docker compose up -d mlflow
dvc repro
python -m mlops.tracking
```

L'expérience `ChatBotHealthCare-NLP` se consulte dans la vue « Model training ».

## DVC

```bash
dvc repro          # génère les intentions et entraîne le classificateur
dvc metrics show
```

Aucun stockage DVC distant n'est configuré : chacun régénère les fichiers avec `dvc repro`.

## Intégration continue

`.github/workflows/ci.yml` lance `pytest` à chaque push sur `main` et à chaque pull request.

## Limites actuelles

- Le monitoring ne distingue pas les langues, et ses compteurs repartent à zéro au redémarrage du backend.
- Les données d'intentions sont synthétiques et pas encore relues : les scores ne mesurent pas la performance réelle.
- Le pipeline DVC ne couvre pas encore le corpus ni l'index RAG.
- La configuration Docker n'a pas été validée avec un LLM réel.
