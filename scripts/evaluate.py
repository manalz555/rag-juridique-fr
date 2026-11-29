"""Évaluation et étude d'ablation de la recherche sur le jeu de test BSARD (222 questions).

Méthode :
- Le seul hyperparamètre ajusté (alpha de la fusion pondérée) est choisi sur le jeu
  d'entraînement (886 questions), jamais sur le jeu de test.
- La profondeur de reranking (50) et la constante RRF (60) sont fixées a priori.
- Les intervalles de confiance à 95 % viennent d'un bootstrap sur les questions.

Usage : python scripts/evaluate.py
Sorties : results/metrics.json, results/RESULTS.md, results/errors.md, results/*.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_juridique.bm25 import BM25  # noqa: E402
from rag_juridique.config import (  # noqa: E402
    DENSE_MODEL,
    INDEX_DIR,
    RERANK_DEPTH,
    RERANK_MAX_LENGTH,
    RERANK_MODEL,
    RESULTS_DIR,
    RRF_K,
)
from rag_juridique.data import load_corpus, load_questions  # noqa: E402
from rag_juridique.dense import DenseIndex  # noqa: E402
from rag_juridique.fusion import rrf, top_k, weighted  # noqa: E402
from rag_juridique.metrics import evaluate_run, ndcg_at_k, recall_at_k  # noqa: E402
from rag_juridique.rerank import Reranker  # noqa: E402

DEPTH = 100
ALPHAS = [round(a, 1) for a in np.linspace(0, 1, 11)]
CACHE = RESULTS_DIR / "cache"
DEPTHS = sorted({10, 20, RERANK_DEPTH})  # profondeurs de reranking analysées
RNG = np.random.default_rng(42)


def first_stage(questions, bm25_stem, bm25_nostem, dense, alphas):
    """Classements (indices de lignes du corpus, top 100) de chaque méthode de premier niveau."""
    qvecs = dense.encode_queries(questions)
    runs = {"bm25_nostem": [], "bm25": [], "dense": [], "rrf": []}
    runs.update({f"weighted_{a}": [] for a in alphas})
    for q, qv in zip(questions, qvecs, strict=True):
        lex = bm25_stem.scores(q)
        sem = dense.scores_from_vector(qv)
        runs["bm25_nostem"].append(top_k(bm25_nostem.scores(q), DEPTH))
        lex_top, sem_top = top_k(lex, DEPTH), top_k(sem, DEPTH)
        runs["bm25"].append(lex_top)
        runs["dense"].append(sem_top)
        runs["rrf"].append(np.array([i for i, _ in rrf([lex_top, sem_top], k=RRF_K, n=DEPTH)]))
        for a in alphas:
            runs[f"weighted_{a}"].append(top_k(weighted(lex, sem, a), DEPTH))
    return runs


def to_ids(runs_idx, id_of_row):
    return [[int(id_of_row[i]) for i in r] for r in runs_idx]


def per_question(run_ids, qrels, fn, k):
    return np.array([fn(r, q, k) for r, q in zip(run_ids, qrels, strict=True)])


def bootstrap_ci(values: np.ndarray, n: int = 2000) -> tuple[float, float]:
    idx = RNG.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_p(a: np.ndarray, b: np.ndarray, n: int = 5000) -> float:
    """p-valeur unilatérale du bootstrap apparié : probabilité que b ne soit pas meilleur que a."""
    diff = b - a
    idx = RNG.integers(0, len(diff), size=(n, len(diff)))
    return float((diff[idx].mean(axis=1) <= 0).mean())


def measure_latency(questions, bm25_stem, bm25_nostem, dense, reranker, corpus_texts, n_rerank=20):
    """Latence moyenne par question (ms), mesurée requête par requête sur CPU."""
    t = {"bm25_nostem": [], "bm25": [], "dense": [], "rrf": [], "rerank": []}
    for i, q in enumerate(questions):
        t0 = time.perf_counter()
        top_k(bm25_nostem.scores(q), DEPTH)
        t["bm25_nostem"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        lex_top = top_k(bm25_stem.scores(q), DEPTH)
        t_lex = time.perf_counter() - t0
        t["bm25"].append(t_lex)
        t0 = time.perf_counter()
        sem_top = top_k(dense.scores(q), DEPTH)
        t_sem = time.perf_counter() - t0
        t["dense"].append(t_sem)
        t0 = time.perf_counter()
        fused = rrf([lex_top, sem_top], k=RRF_K, n=DEPTH)
        t["rrf"].append(t_lex + t_sem + time.perf_counter() - t0)
        if i < n_rerank:
            ids = [j for j, _ in fused[:RERANK_DEPTH]]
            t0 = time.perf_counter()
            reranker.score(q, [corpus_texts[j] for j in ids])
            t["rerank"].append(t["rrf"][-1] + time.perf_counter() - t0)
    return {k: float(np.mean(v) * 1000) for k, v in t.items() if v}


def rerank_scores(questions, qids, rrf_runs, reranker, corpus_texts):
    """Scores du cross-encoder sur les 100 candidats RRF de chaque question (mis en cache)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"rerank_test_{reranker.model_name.replace('/', '__')}_{reranker.max_length}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n, (qid, q, cands) in enumerate(zip(qids, questions, rrf_runs, strict=True), start=1):
        key = str(qid)
        if key in cache and cache[key]["candidates"] == [int(c) for c in cands]:
            continue
        s = reranker.score(q, [corpus_texts[c] for c in cands])
        cache[key] = {"candidates": [int(c) for c in cands], "scores": [float(x) for x in s]}
        if n % 10 == 0:
            path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  reranking : {n}/{len(questions)} questions", flush=True)
    path.write_text(json.dumps(cache), encoding="utf-8")
    return [np.array(cache[str(q)]["scores"]) for q in qids]


def reranked_run(cands: np.ndarray, scores: np.ndarray, depth: int) -> np.ndarray:
    """Les `depth` premiers candidats sont réordonnés par le cross-encoder, la suite est inchangée."""
    head = cands[:depth][np.argsort(-scores[:depth])]
    return np.concatenate([head, cands[depth:]])


# --------------------------------------------------------------------------- graphiques

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
    return plt


def chart_ablation(rows, path):
    plt = _style()
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(rows) + 1.4))
    for j, (metric, color) in enumerate([("R@10", SERIES[0]), ("nDCG@10", SERIES[1])]):
        vals = [r["metrics"][metric] for r in rows]
        bars = ax.barh(y + (j - 0.5) * (h + 0.02), vals, height=h, color=color, label=metric)
        for b, v in zip(bars, vals, strict=True):
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5,
                    color=INK2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["metrics"]["R@10"] for r in rows) * 1.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("Étude d'ablation sur 222 questions de test")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_recall_curve(curves, path):
    plt = _style()
    ks = np.arange(1, DEPTH + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for (label, values), color in zip(curves.items(), SERIES, strict=False):
        ax.plot(ks, values, color=color, linewidth=2, label=label)
    # Étiquettes directes en bout de courbe, écartées verticalement pour ne pas se chevaucher.
    ends = sorted(((v[-1], lab) for lab, v in curves.items()), reverse=True)
    placed: list[float] = []
    for y, label in ends:
        y_text = min([y] + [p - 0.045 for p in placed])
        placed.append(y_text)
        ax.annotate(f"{label} ({y:.2f})", (ks[-1], y), xytext=(ks[-1] * 1.08, y_text), va="center",
                    fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50, 100], ["1", "5", "10", "20", "50", "100"])
    ax.set_xlabel("k (nombre d'articles retournés)")
    ax.set_ylabel("Rappel@k")
    ax.set_ylim(0, 1)
    ax.set_xlim(1, 420)
    ax.set_title("Rappel en fonction du nombre d'articles retournés")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_alpha(alpha_scores, best_alpha, path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = list(alpha_scores)
    ys = [alpha_scores[a] for a in xs]
    ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    ax.axvline(best_alpha, color=INK2, linewidth=1, linestyle="--")
    ax.annotate(f"alpha retenu = {best_alpha}", (best_alpha, min(ys)), xytext=(8, 4),
                textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlabel("alpha (0 = BM25 seul, 1 = dense seul)")
    ax.set_ylabel("nDCG@10 (jeu d'entraînement)")
    ax.set_title("Réglage de la fusion pondérée sur 886 questions d'entraînement")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_categories(cats, path):
    plt = _style()
    cats = sorted(cats, key=lambda c: c["R@10"])
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(cats) + 1.3))
    y = np.arange(len(cats))
    ax.barh(y, [c["R@10"] for c in cats], height=0.6, color=SERIES[0])
    for i, c in enumerate(cats):
        ax.text(c["R@10"] + 0.01, i, f"{c['R@10']:.2f}  (n = {c['n']})", va="center", fontsize=8.5,
                color=INK2)
    ax.set_yticks(y, [c["category"] for c in cats])
    ax.set_xlim(0, 1.05)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rappel@10")
    ax.set_title("Rappel@10 par thème (meilleure configuration)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    id_of_row = corpus["id"].to_numpy()
    ref_of_id = dict(zip(corpus["id"], corpus["reference"], strict=True))
    texts = corpus["doc_text"].tolist()
    train, test = load_questions("train"), load_questions("test")

    bm25_stem = BM25.load(INDEX_DIR / "bm25_stem.pkl")
    bm25_nostem = BM25.load(INDEX_DIR / "bm25_nostem.pkl")
    dense = DenseIndex.load(DENSE_MODEL)
    reranker = Reranker(RERANK_MODEL, max_length=RERANK_MAX_LENGTH)

    print("1/5 Réglage d'alpha sur le jeu d'entraînement...")
    train_runs = first_stage(train["question"].tolist(), bm25_stem, bm25_nostem, dense, ALPHAS)
    train_qrels = [set(r) for r in train["relevant"]]
    alpha_scores = {
        a: evaluate_run(to_ids(train_runs[f"weighted_{a}"], id_of_row), train_qrels)["nDCG@10"] for a in ALPHAS
    }
    best_alpha = max(alpha_scores, key=alpha_scores.get)
    print(f"   alpha retenu : {best_alpha}")

    print("2/5 Recherche de premier niveau sur le jeu de test...")
    questions = test["question"].tolist()
    qrels = [set(r) for r in test["relevant"]]
    runs = first_stage(questions, bm25_stem, bm25_nostem, dense, [best_alpha])

    print(f"3/5 Reranking par cross-encoder ({RERANK_DEPTH} candidats par question, mis en cache)...")
    heads = [r[:RERANK_DEPTH] for r in runs["rrf"]]
    ce_scores = rerank_scores(questions, test["id"].tolist(), heads, reranker, texts)
    for depth in DEPTHS:
        runs[f"rerank_{depth}"] = [reranked_run(c, s, depth) for c, s in zip(runs["rrf"], ce_scores, strict=True)]

    print("4/5 Mesure de la latence...")
    latency = measure_latency(questions, bm25_stem, bm25_nostem, dense, reranker, texts)

    print("5/5 Calcul des métriques et des graphiques...")
    model_short = DENSE_MODEL.split("/")[-1]
    configs = [
        ("bm25_nostem", "BM25 sans racinisation", "bm25_nostem"),
        ("bm25", "BM25 avec racinisation", "bm25"),
        ("dense", f"Dense ({model_short})", "dense"),
        (f"weighted_{best_alpha}", f"Hybride pondéré (alpha = {best_alpha})", "rrf"),
        ("rrf", "Hybride RRF", "rrf"),
        (f"rerank_{RERANK_DEPTH}", f"Hybride RRF + reranker (top {RERANK_DEPTH})", "rerank"),
    ]
    run_ids = {key: to_ids(runs[key], id_of_row) for key in runs}
    rows = []
    for key, label, lat_key in configs:
        m = evaluate_run(run_ids[key], qrels)
        ndcg = per_question(run_ids[key], qrels, ndcg_at_k, 10)
        r10 = per_question(run_ids[key], qrels, recall_at_k, 10)
        rows.append({
            "key": key, "label": label, "metrics": m, "latency_ms": latency[lat_key],
            "ci95": {"nDCG@10": bootstrap_ci(ndcg), "R@10": bootstrap_ci(r10)},
        })

    def ndcg_of(key):
        return per_question(run_ids[key], qrels, ndcg_at_k, 10)

    final_key = f"rerank_{RERANK_DEPTH}"
    significance = {
        "weighted_vs_bm25": paired_p(ndcg_of("bm25"), ndcg_of(f"weighted_{best_alpha}")),
        "rrf_vs_bm25": paired_p(ndcg_of("bm25"), ndcg_of("rrf")),
        "rrf_vs_dense": paired_p(ndcg_of("dense"), ndcg_of("rrf")),
        "rerank_vs_rrf": paired_p(ndcg_of("rrf"), ndcg_of(final_key)),
        "final_vs_bm25": paired_p(ndcg_of("bm25"), ndcg_of(final_key)),
    }
    depth_rows = {d: evaluate_run(run_ids[f"rerank_{d}"], qrels) for d in DEPTHS}

    test = test.assign(r10=per_question(run_ids[final_key], qrels, recall_at_k, 10))
    cats = [
        {"category": c, "n": int(len(g)), "R@10": float(g["r10"].mean())}
        for c, g in test.groupby("category")
    ]

    metrics = {
        "dataset": "BSARD (test, 222 questions ; corpus de 22 633 articles)",
        "dense_model": DENSE_MODEL, "rerank_model": RERANK_MODEL, "rerank_depth": RERANK_DEPTH,
        "rerank_max_length": RERANK_MAX_LENGTH,
        "rrf_k": RRF_K, "best_alpha_on_train": best_alpha, "alpha_sweep_train_ndcg10": alpha_scores,
        "configs": rows, "rerank_depth_analysis": depth_rows, "paired_bootstrap_p": significance,
        "categories": cats,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    chart_ablation(rows, RESULTS_DIR / "ablation.png")
    curves = {}
    for key, label in [("bm25", "BM25"), ("dense", "Dense"), ("rrf", "Hybride RRF"),
                       (final_key, "RRF + reranker")]:
        curves[label] = [np.mean([recall_at_k(r, q, k) for r, q in zip(run_ids[key], qrels, strict=True)])
                         for k in range(1, DEPTH + 1)]
    chart_recall_curve(curves, RESULTS_DIR / "recall_curve.png")
    chart_alpha(alpha_scores, best_alpha, RESULTS_DIR / "alpha_sweep.png")
    chart_categories(cats, RESULTS_DIR / "categories.png")

    write_markdown(metrics, rows, depth_rows, significance)
    write_errors(test, run_ids[final_key], qrels, ref_of_id)
    print((RESULTS_DIR / "RESULTS.md").read_text(encoding="utf-8"))


def write_markdown(metrics, rows, depth_rows, significance) -> None:
    lines = [
        "# Résultats de l'évaluation",
        "",
        f"Jeu de test BSARD : 222 questions réelles, 22 633 articles. Modèle dense : `{metrics['dense_model']}`. "
        f"Reranker : `{metrics['rerank_model']}`.",
        "",
        "| Configuration | R@5 | R@10 | R@20 | R@100 | MRR@10 | nDCG@10 (IC 95 %) | Latence CPU |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        m, lo_hi = r["metrics"], r["ci95"]["nDCG@10"]
        lines.append(
            f"| {r['label']} | {m['R@5']:.3f} | {m['R@10']:.3f} | {m['R@20']:.3f} | {m['R@100']:.3f} | "
            f"{m['MRR@10']:.3f} | {m['nDCG@10']:.3f} ({lo_hi[0]:.3f} à {lo_hi[1]:.3f}) | "
            f"{r['latency_ms']:.0f} ms |"
        )
    lines += [
        "",
        "## Profondeur de reranking (analyse, non utilisée pour choisir la configuration)",
        "",
        "| Candidats reclassés | R@10 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|",
    ]
    for d, m in depth_rows.items():
        lines.append(f"| {d} | {m['R@10']:.3f} | {m['MRR@10']:.3f} | {m['nDCG@10']:.3f} |")
    lines += [
        "",
        "## Significativité (bootstrap apparié sur nDCG@10, p unilatéral)",
        "",
        f"- Hybride pondéré contre BM25 : p = {significance['weighted_vs_bm25']:.4f}",
        f"- Hybride RRF contre BM25 : p = {significance['rrf_vs_bm25']:.4f}",
        f"- Hybride RRF contre dense seul : p = {significance['rrf_vs_dense']:.4f}",
        f"- Reranker contre hybride RRF : p = {significance['rerank_vs_rrf']:.4f}",
        f"- Configuration finale contre BM25 : p = {significance['final_vs_bm25']:.4f}",
        "",
        f"Alpha de la fusion pondérée choisi sur le jeu d'entraînement : {metrics['best_alpha_on_train']}.",
    ]
    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_errors(test, final_run, qrels, ref_of_id, n=8) -> None:
    """Questions où la meilleure configuration ne retrouve aucun article pertinent dans le top 10."""
    lines = ["# Analyse d'erreurs", "",
             "Questions de test pour lesquelles aucun article pertinent n'apparaît dans les 10 premiers résultats "
             "de la meilleure configuration.", ""]
    misses = [i for i in range(len(test)) if test["r10"].iloc[i] == 0]
    lines.append(f"{len(misses)} questions sur {len(test)} sont concernées. Exemples :")
    lines.append("")
    for i in misses[:n]:
        row = test.iloc[i]
        expected = [ref_of_id[a] for a in sorted(qrels[i])][:3]
        got = [ref_of_id[a] for a in final_run[i][:3]]
        lines += [f"### {row['question']}", f"- Thème : {row['category']} / {row['subcategory']}",
                  f"- Articles attendus ({len(qrels[i])}) : " + " ; ".join(expected),
                  "- Trois premiers résultats : " + " ; ".join(got), ""]
    (RESULTS_DIR / "errors.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
