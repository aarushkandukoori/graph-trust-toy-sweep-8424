"""Graph trust sweep on synthetic graphs (toy illustration on synthetic data).

Inspired by Xu et al., Graph Anomaly Detection as Finite-Horizon Control:
Training-Free Scoring via Empirical Bayes (arXiv:2609.38424).

Question the toy asks: if a node's normal template is
    t_i = alpha * (mean of neighbor features) + (1 - alpha) * (global mean),
how does anomaly ranking (AUROC) change as alpha, the graph trust, moves
from 0 to 1? Two planted anomaly types and three homophily levels are used.
All design choices (sizes, grids, seeds) are this toy's own.

Run from the repo root:   python3 src/run_demo.py
Needs only the Python standard library. matplotlib is used if present.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from toy_graph import (auroc, column_means, edge_homophily,  # noqa: E402
                       make_toy_graph, neighbor_means, trust_scores)
from plotting import make_figure  # noqa: E402

ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

ALPHAS = [round(0.1 * i, 1) for i in range(11)]
HOMOPHILY = [0.9, 0.6, 0.3]
N_SEEDS = 5
N_NODES = 400


def tag(h):
    """Short key for a homophily level, for example 0.9 gives h90."""
    return "h%02d" % int(round(100 * h))


def sweep(h):
    """Mean AUROC per alpha over seeds for one homophily target.

    Returns curves for contextual anomalies, ring anomalies and both types
    together (each against normal nodes), plus the mean measured homophily.
    Labels are used only to compute AUROC, never inside the score.
    """
    sums = {key: [0.0] * len(ALPHAS) for key in ("ctx", "ring", "both")}
    hom = 0.0
    for s in range(N_SEEDS):
        g = make_toy_graph(seed=1000 + 100 * s + int(round(100 * h)),
                           n=N_NODES, homophily=h)
        x, adj, labels = g["x"], g["adj"], g["labels"]
        hom += edge_homophily(adj, g["comm"], labels)
        m = neighbor_means(x, adj)
        xbar = column_means(x)
        for k, a in enumerate(ALPHAS):
            sc = trust_scores(x, m, xbar, a)
            normal = [sc[i] for i in range(len(sc)) if labels[i] == 0]
            ctx = [sc[i] for i in range(len(sc)) if labels[i] == 1]
            ring = [sc[i] for i in range(len(sc)) if labels[i] == 2]
            sums["ctx"][k] += auroc(ctx, normal)
            sums["ring"][k] += auroc(ring, normal)
            sums["both"][k] += auroc(ctx + ring, normal)
    curves = {key: [v / N_SEEDS for v in vals] for key, vals in sums.items()}
    return curves, hom / N_SEEDS


def main():
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)

    curves, measured, best = {}, {}, {}
    for h in HOMOPHILY:
        curves[h], measured[h] = sweep(h)
        both = curves[h]["both"]
        k = max(range(len(ALPHAS)), key=lambda i: both[i])
        best[h] = (ALPHAS[k], both[k])

    c90 = curves[0.9]
    panels = [
        {"title": "h = 0.9: AUROC by anomaly type",
         "series": [("contextual (feature swap)", c90["ctx"]),
                    ("collusive ring", c90["ring"]),
                    ("both types", c90["both"])]},
        {"title": "Both anomaly types at three homophily levels",
         "series": [("target h = %.1f" % h, curves[h]["both"])
                    for h in HOMOPHILY],
         "marks": [best[h] for h in HOMOPHILY],
         "mark_label": "best alpha"},
    ]
    backend = make_figure(os.path.join(RESULTS, "figure.png"), ALPHAS, panels,
                          "Synthetic data (toy): anomaly AUROC vs graph trust alpha",
                          "graph trust alpha (weight on neighbor mean)",
                          "AUROC (mean over seeds)")

    results = {
        "ctx_auc_a0_h90": round(c90["ctx"][0], 3),
        "ctx_auc_a1_h90": round(c90["ctx"][-1], 3),
        "ring_auc_a0_h90": round(c90["ring"][0], 3),
        "ring_auc_a1_h90": round(c90["ring"][-1], 3),
    }
    for h in HOMOPHILY:
        results["best_alpha_" + tag(h)] = best[h][0]
    results["both_auc_best_h90"] = round(best[0.9][1], 3)
    results["both_auc_best_h30"] = round(best[0.3][1], 3)
    results["n_nodes"] = N_NODES
    results["n_seeds"] = N_SEEDS
    results["plot_backend"] = backend
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Toy graph trust sweep on synthetic data")
    print("%d nodes, %d seeds per setting, alpha from 0.0 to 1.0 in steps of 0.1"
          % (N_NODES, N_SEEDS))
    print("")
    print("Both anomaly types together (AUROC, mean over seeds)")
    print("target h  measured h  best alpha  at best  at alpha=0  at alpha=1")
    for h in HOMOPHILY:
        both = curves[h]["both"]
        print("  %.1f       %.2f        %.1f       %.3f     %.3f       %.3f"
              % (h, measured[h], best[h][0], best[h][1], both[0], both[-1]))
    print("")
    print("At target h = 0.9, contextual AUROC is %.3f at alpha=0 and %.3f at alpha=1"
          % (c90["ctx"][0], c90["ctx"][-1]))
    print("At target h = 0.9, ring AUROC is %.3f at alpha=0 and %.3f at alpha=1"
          % (c90["ring"][0], c90["ring"][-1]))
    print("")
    print("Figure drawn with: %s" % backend)
    print("Wrote results/results.json and results/figure.png in %.1f s"
          % (time.time() - t0))


if __name__ == "__main__":
    main()
