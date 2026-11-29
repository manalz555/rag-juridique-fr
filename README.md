# RAG juridique FR : un RAG évalué comme en recherche

[![CI](https://github.com/manalz555/rag-juridique-fr/actions/workflows/ci.yml/badge.svg)](https://github.com/manalz555/rag-juridique-fr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)

Un système de questions-réponses juridiques en français qui retrouve, parmi **22 633 articles de loi
belges**, ceux qui répondent à la question d'un citoyen, puis rédige une réponse qui **cite ses sources**.

La plupart des RAG s'arrêtent à la démo. Celui-ci est **mesuré** sur **222 questions réelles de citoyens,
annotées par des juristes** (jeu de données BSARD, ACL 2022). Il comprend une étude d'ablation, des
intervalles de confiance, des tests de significativité et une analyse d'erreurs.

## Résultats en bref

| Configuration | Rappel@10 | MRR@10 | nDCG@10 (IC 95 %) |
|---|---|---|---|
| BM25 (référence) | 0.301 | 0.278 | 0.242 (0.199 à 0.286) |
| Dense seul (multilingual-e5-small) | 0.233 | 0.210 | 0.175 (0.141 à 0.211) |
| Hybride RRF (BM25 + dense) | 0.315 | 0.258 | 0.235 (0.195 à 0.278) |
| **Hybride RRF + reranker** | **0.359** | **0.325** | **0.288 (0.244 à 0.331)** |

- **+19 % de nDCG@10 et +19 % de rappel@10** par rapport au BM25, avec un écart significatif (bootstrap apparié, p < 0,01).
- **Le reranker est le levier principal** : il améliore la fusion RRF de 0,235 à 0,288 en nDCG@10 (p < 0,001).
- **Résultat contre-intuitif** : le modèle d'embeddings générique seul fait *moins bien* que le BM25 sur le vocabulaire juridique.
- **La manière de fusionner compte** : la fusion pondérée (réglée sur le jeu d'entraînement) bat le BM25 de façon significative, la fusion RRF non.

![Étude d'ablation](results/ablation.png)

Tous les chiffres, la latence et la profondeur de reranking sont dans [results/RESULTS.md](results/RESULTS.md).

## Architecture

```mermaid
flowchart LR
    Q[Question] --> B[BM25 codé à la main<br/>matrice creuse]
    Q --> D[Embeddings E5<br/>similarité cosinus]
    B --> F[Fusion RRF<br/>100 candidats]
    D --> F
    F --> R[Cross-encoder<br/>reclasse les 50 premiers]
    R --> G[Claude : réponse citée<br/>citations vérifiées]
    R --> X[Mode extractif<br/>sans clé API]
```

| Étape | Choix | Pourquoi |
|---|---|---|
| Recherche lexicale | BM25 implémenté avec SciPy, racinisation Snowball française | Rapide (1 ms par requête) et précis sur les termes juridiques |
| Recherche sémantique | `intfloat/multilingual-e5-small`, produit scalaire NumPy exact | 22 633 vecteurs tiennent en 35 Mo : un index approché n'apporterait rien |
| Fusion | Reciprocal Rank Fusion (k = 60) | Combine deux classements sans calibrer les scores |
| Reranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` sur 50 candidats, 256 tokens | Lit la question et l'article ensemble : plus précis |
| Génération | Claude via le SDK Anthropic, avec repli de modèle en cas de refus | Chaque citation `[n]` est vérifiée contre les sources fournies |
| Sans clé API | Mode extractif | Le projet se teste gratuitement, de bout en bout |

## Méthodologie d'évaluation

- **Aucun réglage sur le jeu de test.** Le seul hyperparamètre ajusté (alpha de la fusion pondérée) est choisi sur les 886 questions d'entraînement. La constante RRF et la profondeur de reranking sont fixées a priori.
- **Intervalles de confiance à 95 %** par bootstrap sur les questions (2 000 rééchantillonnages).
- **Tests de significativité** par bootstrap apparié (5 000 rééchantillonnages).
- **Analyse d'erreurs** : les questions ratées sont listées avec les articles attendus et obtenus dans [results/errors.md](results/errors.md).

<p align="center">
  <img src="results/recall_curve.png" width="49%" alt="Rappel en fonction de k">
  <img src="results/categories.png" width="49%" alt="Rappel par thème">
</p>

## Démarrage rapide

Il faut Python 3.10 ou plus récent, et environ 2,5 Go d'espace disque (bibliothèques, modèles et index).
Aucun GPU n'est nécessaire.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

Sous Linux ou macOS, remplace `.venv/Scripts/python.exe` par `.venv/bin/python`.

```bash
python scripts/build_index.py     # télécharge BSARD, construit BM25 et embeddings (~45 min sur CPU)
python scripts/evaluate.py        # étude d'ablation complète, graphiques et rapports
streamlit run app/streamlit_app.py                       # interface sur http://localhost:8501
uvicorn rag_juridique.api:app --app-dir src --port 8000  # API sur http://localhost:8000/docs
pytest -q                                                # 30 tests
```

Pour activer la génération par Claude, copie `.env.example` en `.env` et renseigne `ANTHROPIC_API_KEY`.
Sans clé, le système répond en mode extractif.

### API

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Peut-on contester une reconnaissance de paternité ?", "k": 5}'
```

La réponse contient le texte, les citations valides et invalides, les sources et la latence de chaque étape.
Les modes de recherche disponibles sont `bm25`, `dense`, `hybrid` et `hybrid_rerank`.

### Docker

Construis d'abord les index sur ta machine avec `scripts/build_index.py`, puis :

```bash
docker compose up --build    # API sur le port 8000, interface sur le port 8501
```

## Structure du projet

```
src/rag_juridique/   bm25.py, dense.py, fusion.py, rerank.py, pipeline.py, generate.py, api.py, metrics.py
scripts/             build_index.py (indexation), evaluate.py (étude d'ablation)
app/                 streamlit_app.py (interface)
tests/               30 tests : recherche, métriques, génération, API
results/             métriques, graphiques, analyse d'erreurs
docs/GUIDE.md        explication détaillée de chaque choix technique
```

## Limites

- **Rappel encore modeste** : pour 103 questions sur 222, aucun article pertinent n'apparaît dans le top 10. Certaines questions attendent jusqu'à 57 articles.
- **Latence du reranker sur CPU** : environ 5 secondes par question. Sur GPU, ce serait moins de 100 ms.
- **Modèles utilisés sans fine-tuning.** Entraîner E5 sur les questions d'entraînement BSARD est la piste d'amélioration la plus prometteuse.
- **Droit belge uniquement.** Le pipeline est réutilisable pour un autre corpus, par exemple le droit français.
- Ce système fournit une **information générale**, pas un avis juridique.

## Données et licences

- Code : licence MIT.
- Données : [BSARD](https://huggingface.co/datasets/maastrichtlawtech/bsard), Louis et Spanakis, *A Statutory Article Retrieval Dataset in French*, ACL 2022. Licence CC BY-NC-SA 4.0 : usage non commercial uniquement.
