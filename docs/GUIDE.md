# Guide de construction : comprendre et refaire ce projet étape par étape

Ce guide explique **chaque outil**, **chaque choix technique** et **l'ordre de construction** du projet.
Lis-le en entier avant ton premier post LinkedIn : en entretien, on te demandera surtout *pourquoi* tu as
fait chaque choix, pas seulement *comment*.

---

## 1. Le projet en une phrase

Un système de questions-réponses juridiques en français qui retrouve, parmi 22 633 articles de loi, ceux
qui répondent à la question d'un citoyen, rédige une réponse qui les cite, et dont la qualité est
**mesurée** sur 222 questions réelles annotées par des juristes.

Le mot important est **mesurée**. La plupart des RAG publiés sur LinkedIn sont des démos jamais évaluées.
Le tien a un benchmark, une étude d'ablation, des intervalles de confiance et une analyse d'erreurs.

---

## 2. Les outils et pourquoi chacun

| Outil | Rôle dans le projet | Pourquoi ce choix |
|---|---|---|
| **Python 3.12** | Langage principal | Standard de l'IA et de la data science |
| **uv** | Création de l'environnement virtuel et installation des paquets | 10 à 100 fois plus rapide que pip, de plus en plus adopté en entreprise |
| **pandas** | Chargement des CSV du corpus et des questions | Outil de base pour manipuler des tableaux |
| **NumPy et SciPy** | Calcul des scores, matrice creuse du BM25 | Le BM25 est codé à la main avec une matrice creuse : ça prouve que tu comprends l'algorithme |
| **PyStemmer** | Racinisation du français (« licenciements » devient « licenci ») | Implémentation rapide de l'algorithme Snowball |
| **sentence-transformers** | Embeddings (modèle E5) et cross-encoder (reranker) | La bibliothèque de référence pour la recherche sémantique |
| **PyTorch (version CPU)** | Moteur qui fait tourner les modèles | Aucun GPU nécessaire pour ce projet |
| **Hugging Face Hub** | Source du jeu de données BSARD et des modèles pré-entraînés | La plateforme centrale de l'IA open source |
| **SDK Anthropic** | Génération de la réponse rédigée avec Claude (optionnelle) | Avec repli automatique en mode extractif si aucune clé n'est configurée |
| **FastAPI** | API REST (`/search`, `/ask`, `/health`) | Le framework d'API Python le plus utilisé en production ML |
| **Streamlit** | Interface web de démonstration | Une interface propre en 100 lignes, idéale pour la vidéo LinkedIn |
| **matplotlib** | Graphiques de résultats | Produit les images du README et du post |
| **pytest** | 30 tests automatisés | Montre que ton code est fiable |
| **ruff** | Linter (vérifie le style et les erreurs courantes) | Rapide, devenu le standard Python |
| **Docker et docker-compose** | Lancer l'API et l'interface dans des conteneurs | Compétence attendue pour tout poste ML en production |
| **GitHub Actions** | Intégration continue : lint et tests à chaque push | Le badge vert dans le README rassure les recruteurs |

---

## 3. L'architecture

```mermaid
flowchart LR
    Q[Question du citoyen] --> B[BM25<br/>mots-clés]
    Q --> D[Dense E5<br/>sens de la phrase]
    B --> F[Fusion RRF<br/>100 candidats]
    D --> F
    F --> R[Cross-encoder<br/>reclasse les 50 premiers]
    R --> G[Claude<br/>réponse citée]
    R --> X[Mode extractif<br/>si pas de clé API]
    G --> C[Vérification<br/>des citations]
```

### Pourquoi trois étapes de recherche ?

1. **BM25 (recherche lexicale).** Il compte les mots communs entre la question et l'article, en donnant
   plus de poids aux mots rares. Il est excellent sur les termes précis (« préavis », « indexation ») mais
   rate les reformulations : « quitter mon logement » ne contient pas le mot « bail ».
2. **Recherche dense (embeddings).** Un réseau de neurones transforme chaque texte en un vecteur de 384
   nombres qui représente son *sens*. Deux textes de sens proche ont des vecteurs proches, même sans mot
   commun. Il comprend les reformulations mais rate parfois les termes juridiques exacts.
3. **Fusion RRF (Reciprocal Rank Fusion).** On combine les deux classements avec la formule
   `score = 1/(60 + rang_bm25) + 1/(60 + rang_dense)`. Un article bien classé par les deux méthodes remonte.
   RRF n'utilise que les rangs, donc pas besoin de rendre les scores comparables.
4. **Reranking par cross-encoder.** Les deux méthodes précédentes encodent la question et l'article
   *séparément*, ce qui est rapide mais approximatif. Le cross-encoder lit la question et l'article
   *ensemble* : il est beaucoup plus précis mais trop lent pour 22 633 articles. On l'applique donc
   seulement aux 50 meilleurs candidats. C'est le compromis classique « rappel d'abord, précision ensuite ».

### Pourquoi le mode extractif ?

Une clé d'API payante ne doit pas être nécessaire pour tester ton projet. Sans clé, le système affiche
les extraits des articles trouvés. Le recruteur peut cloner et lancer le projet gratuitement.

---

## 4. L'évaluation : la partie qui fait la différence

### Le jeu de données BSARD

BSARD (*Belgian Statutory Article Retrieval Dataset*) a été publié à la conférence ACL 2022 par des
chercheurs de l'université de Maastricht. Il contient 22 633 articles de 34 codes de loi belges et plus de
1 100 questions posées par de vrais citoyens. Pour chaque question, des juristes ont indiqué quels articles
y répondent. C'est ce qui permet de **mesurer objectivement** la qualité de la recherche.

### Les métriques, expliquées simplement

| Métrique | Question à laquelle elle répond |
|---|---|
| **Rappel@k** | Quelle part des articles pertinents se trouve dans les k premiers résultats ? |
| **MRR@10** | En moyenne, à quel rang apparaît le premier bon article ? (1 = toujours premier) |
| **nDCG@10** | Les bons articles sont-ils placés tout en haut de la liste ? |
| **Latence** | Combien de millisecondes pour répondre, sur un processeur ordinaire ? |

### Les trois règles de rigueur que tu peux citer en entretien

1. **Pas de réglage sur le jeu de test.** Le seul paramètre ajusté (alpha de la fusion pondérée) est
   choisi sur les 886 questions d'entraînement. Les autres valeurs (RRF k = 60, profondeur de reranking 50)
   sont fixées à l'avance.
2. **Intervalles de confiance.** Avec 222 questions, un écart de 0,01 peut être du hasard. Le bootstrap
   rééchantillonne les questions 2 000 fois pour donner une fourchette à 95 %.
3. **Test de significativité.** Le bootstrap apparié vérifie qu'une amélioration (par exemple le reranker)
   n'est pas due au hasard.

---

## 5. Comment le refaire toi-même, phase par phase

Si tu veux pouvoir tout expliquer, refais chaque phase en lisant le code correspondant.

| Phase | Ce que tu fais | Fichiers | Ce que tu apprends |
|---|---|---|---|
| 1 | Télécharger BSARD, explorer les données avec pandas | `src/rag_juridique/data.py` | Structure d'un benchmark de recherche |
| 2 | Coder le BM25 à la main | `text.py`, `bm25.py` | TF-IDF, BM25, matrices creuses |
| 3 | Écrire les métriques et les tester | `metrics.py`, `tests/test_metrics.py` | Rappel, MRR, nDCG |
| 4 | Ajouter les embeddings E5 | `dense.py` | Recherche sémantique, similarité cosinus |
| 5 | Fusionner les deux | `fusion.py` | RRF, normalisation des scores |
| 6 | Ajouter le reranker | `rerank.py` | Bi-encoder contre cross-encoder |
| 7 | Lancer l'étude d'ablation | `scripts/evaluate.py` | Méthode expérimentale, bootstrap |
| 8 | Ajouter la génération citée | `generate.py` | Prompting, vérification des citations |
| 9 | Exposer en API et interface | `api.py`, `app/streamlit_app.py` | FastAPI, Streamlit |
| 10 | Tests, Docker, CI | `tests/`, `Dockerfile`, `.github/` | Industrialisation |

---

## 6. Lancer le projet sur ta machine

Toutes les commandes se lancent depuis le dossier du projet, dans PowerShell.

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Construire les index. Le BM25 prend quelques secondes, les embeddings environ 45 minutes sur un CPU
8 cœurs. C'est à faire une seule fois.

```powershell
.venv\Scripts\python.exe scripts\build_index.py
```

Lancer l'évaluation complète (environ 30 minutes la première fois, quelques minutes ensuite grâce au cache) :

```powershell
.venv\Scripts\python.exe scripts\evaluate.py
```

Lancer l'interface web, puis ouvrir http://localhost:8501 :

```powershell
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

Lancer l'API, puis ouvrir http://localhost:8000/docs pour la tester :

```powershell
.venv\Scripts\uvicorn.exe rag_juridique.api:app --app-dir src --port 8000
```

Lancer les tests :

```powershell
.venv\Scripts\python.exe -m pytest -q
```

### Activer la génération par Claude (optionnel)

Copie `.env.example` en `.env` et renseigne ta clé `ANTHROPIC_API_KEY`, créée sur console.anthropic.com.
Sans clé, tout fonctionne en mode extractif.

---

## 7. Le dépôt GitHub

Le projet est publié sur https://github.com/manalz555/rag-juridique-fr. Pour envoyer une modification,
depuis le dossier du projet :

```powershell
git add .
```

```powershell
git commit -m "Description courte de la modification"
```

```powershell
git push
```

Après chaque push, l'onglet **Actions** de GitHub relance le lint et les tests. Pense à épingler le dépôt
sur ton profil GitHub pour qu'il soit visible en premier.

---

## 8. Les questions qu'on te posera en entretien

**« Pourquoi ne pas utiliser seulement les embeddings ? »**
Parce que sur ce domaine, le modèle d'embeddings générique seul fait moins bien que le BM25
(nDCG@10 de 0,175 contre 0,242). Le vocabulaire juridique est très spécifique et le modèle n'a pas été
entraîné dessus. Les deux méthodes restent complémentaires : la fusion pondérée bat le BM25 de façon
significative (p < 0,001). La fusion RRF, elle, ne le bat pas significativement (p = 0,66), ce qui montre
que *la manière* de fusionner compte autant que le fait de fusionner. Le reranker apporte ensuite le gain
le plus net, et la configuration finale bat le BM25 de 19 % en nDCG@10 (p < 0,01).

**« Si la fusion pondérée est meilleure que RRF, pourquoi garder RRF dans le pipeline final ? »**
Parce que l'architecture finale a été fixée avant de regarder les résultats de test. Changer de fusion
après avoir vu le test reviendrait à régler le système sur le test. La bonne suite est de refaire ce choix
sur le jeu d'entraînement, puis de valider une seule fois sur le test.

**« Pourquoi pas une base vectorielle comme Qdrant ou FAISS ? »**
Avec 22 633 vecteurs de 384 dimensions, un produit matriciel NumPy exact prend environ une milliseconde.
Un index approché ajouterait de la complexité et une perte de précision sans gain. Je passerais à FAISS
ou Qdrant au-delà de quelques millions de documents.

**« Comment as-tu évité le surapprentissage sur le jeu de test ? »**
Le seul hyperparamètre ajusté l'a été sur le jeu d'entraînement. Les autres ont été fixés avant de regarder
les résultats de test.

**« Que ferais-tu avec plus de temps ou un GPU ? »**
Fine-tuner le modèle d'embeddings sur les 886 questions d'entraînement, essayer des modèles plus grands
(multilingual-e5-large, BGE-M3), et évaluer la qualité des réponses générées avec un juge LLM en plus de la
recherche.

**« Quelle est la principale limite ? »**
Pour 103 questions sur 222, aucun article pertinent n'apparaît dans les 10 premiers résultats. Certaines
questions demandent des dizaines d'articles (jusqu'à 57), d'autres utilisent un vocabulaire courant très
éloigné du texte de loi. L'analyse d'erreurs est dans `results/errors.md`. Deuxième limite : le reranker
prend environ 5 secondes par question sur CPU. Sur GPU, ce serait moins de 100 millisecondes.

---

## 9. Pour aller plus loin (version 2 du projet)

- Fine-tuner le modèle E5 sur les questions d'entraînement BSARD (gain attendu important).
- Appliquer le reranker aux candidats de la fusion pondérée, en choisissant la configuration sur le jeu
  d'entraînement.
- Évaluer la fidélité des réponses générées avec un juge LLM (taux d'hallucination, citations correctes).
- Déployer l'interface sur Hugging Face Spaces pour avoir un lien public dans le post.
- Ajouter un corpus français (Code du travail, via Légifrance) en réutilisant tout le pipeline.
