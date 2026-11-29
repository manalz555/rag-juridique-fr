# Post LinkedIn prêt à publier

## Avant de publier

1. Vérifie que le badge de CI est vert sur https://github.com/manalz555/rag-juridique-fr.
2. Enregistre une vidéo de 30 à 45 secondes de l'interface Streamlit :
clique sur un exemple, montre la réponse, puis ouvre une source. Sous Windows, la touche
Windows + Alt + R lance l'enregistrement de l'écran avec la Xbox Game Bar.
3. Prépare le visuel `results/ablation.png` en deuxième image, ou fais un carrousel PDF avec
`ablation.png`, `recall_curve.png` et `categories.png`.
4. Publie entre le mardi et le jeudi, le matin. Reste disponible une heure pour répondre aux commentaires.

---

## Version principale (post de résultats)

J'ai construit un assistant juridique en français… puis je l'ai évalué comme en recherche.

La plupart des démos RAG s'arrêtent à « ça a l'air de marcher ». Je voulais savoir si le mien marchait vraiment.

Le problème : retrouver, parmi 22 633 articles de loi belges, ceux qui répondent à la question d'un citoyen.

Ce que j'ai construit :
- Un BM25 codé à la main avec des matrices creuses
- Une recherche sémantique avec des embeddings multilingues E5
- Une fusion des deux classements, puis un cross-encoder qui reclasse les 50 meilleurs candidats
- Une réponse rédigée par un LLM, dont chaque citation est vérifiée contre les sources
- Une API FastAPI, une interface Streamlit, Docker, 30 tests et de l'intégration continue

L'évaluation : 222 questions réelles de citoyens, annotées par des juristes (jeu de données BSARD, ACL 2022).

Les résultats :
- +19 % de nDCG@10 par rapport au BM25, avec un écart statistiquement significatif
- Le reranker est le levier principal : de 0,235 à 0,288 en nDCG@10
- Surprise : les embeddings seuls font MOINS bien que le BM25 sur le vocabulaire juridique

Ce qui m'a le plus appris : la fusion RRF, souvent présentée comme la solution par défaut, ne bat pas le BM25 de façon significative sur ce corpus. La fusion pondérée, si. La manière de combiner compte autant que les briques elles-mêmes.

Et j'ai gardé une règle stricte : aucun réglage sur le jeu de test. Le seul hyperparamètre ajusté l'a été sur les 886 questions d'entraînement, et chaque résultat a son intervalle de confiance.

Les limites, honnêtement : pour près de la moitié des questions, aucun bon article n'est dans le top 10. La prochaine étape est de fine-tuner le modèle d'embeddings sur le domaine juridique.

Code, résultats et analyse d'erreurs en commentaire. Je prends tous les retours, surtout critiques.

#IA #RAG #NLP #MachineLearning #DataScience #LegalTech #Python

---

## Premier commentaire (à publier juste après le post)

Le code complet, l'étude d'ablation et l'analyse d'erreurs sont ici : https://github.com/manalz555/rag-juridique-fr

Le jeu de données BSARD a été publié par Antoine Louis et Gerasimos Spanakis (université de Maastricht) à ACL 2022. Merci à eux d'avoir rendu ce benchmark ouvert.

---

## Version courte (si tu préfères un post plus léger)

Un RAG, ça se mesure.

J'ai construit un assistant juridique qui cherche dans 22 633 articles de loi, et je l'ai évalué sur 222 vraies questions de citoyens annotées par des juristes.

Recherche hybride (BM25 + embeddings), reranking par cross-encoder, réponses avec citations vérifiées.

Résultat : +19 % de qualité de classement par rapport au BM25 seul, statistiquement significatif.

Le plus surprenant : les embeddings seuls faisaient moins bien que le bon vieux BM25 sur le vocabulaire juridique.

Code et résultats en commentaire.

#IA #RAG #NLP #DataScience

---

## Idées de posts suivants (un par semaine)

1. **Post pédagogique** : « BM25 expliqué en 5 lignes de code », avec un schéma de la formule.
2. **Post d'échec** : « Pourquoi mes embeddings faisaient moins bien qu'un algorithme de 1994 ».
3. **Post pédagogique** : « Bi-encoder ou cross-encoder : la différence en un schéma ».
4. **Post de méthode** : « Pourquoi je ne règle jamais mes hyperparamètres sur le jeu de test ».
5. **Post de suite** : les résultats du fine-tuning du modèle d'embeddings (version 2 du projet).
