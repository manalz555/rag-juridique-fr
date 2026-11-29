# Résultats de l'évaluation

Jeu de test BSARD : 222 questions réelles, 22 633 articles. Modèle dense : `intfloat/multilingual-e5-small`. Reranker : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.

| Configuration | R@5 | R@10 | R@20 | R@100 | MRR@10 | nDCG@10 (IC 95 %) | Latence CPU |
|---|---|---|---|---|---|---|---|
| BM25 sans racinisation | 0.227 | 0.288 | 0.359 | 0.559 | 0.286 | 0.245 (0.201 à 0.290) | 1 ms |
| BM25 avec racinisation | 0.228 | 0.301 | 0.385 | 0.579 | 0.278 | 0.242 (0.199 à 0.286) | 1 ms |
| Dense (multilingual-e5-small) | 0.165 | 0.233 | 0.321 | 0.521 | 0.210 | 0.175 (0.141 à 0.211) | 55 ms |
| Hybride pondéré (alpha = 0.5) | 0.268 | 0.354 | 0.414 | 0.616 | 0.298 | 0.274 (0.232 à 0.317) | 56 ms |
| Hybride RRF | 0.233 | 0.315 | 0.419 | 0.627 | 0.258 | 0.235 (0.195 à 0.278) | 56 ms |
| Hybride RRF + reranker (top 50) | 0.290 | 0.359 | 0.434 | 0.627 | 0.325 | 0.288 (0.244 à 0.331) | 5537 ms |

## Profondeur de reranking (analyse, non utilisée pour choisir la configuration)

| Candidats reclassés | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| 10 | 0.315 | 0.296 | 0.264 |
| 20 | 0.345 | 0.316 | 0.277 |
| 50 | 0.359 | 0.325 | 0.288 |

## Significativité (bootstrap apparié sur nDCG@10, p unilatéral)

- Hybride pondéré contre BM25 : p = 0.0004
- Hybride RRF contre BM25 : p = 0.6600
- Hybride RRF contre dense seul : p = 0.0000
- Reranker contre hybride RRF : p = 0.0004
- Configuration finale contre BM25 : p = 0.0084

Alpha de la fusion pondérée choisi sur le jeu d'entraînement : 0.5.
