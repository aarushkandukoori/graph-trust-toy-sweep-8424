"""Toy synthetic graph and graph-trust residual scores.

Toy illustration on synthetic data. Inspired by Xu et al., Graph Anomaly
Detection as Finite-Horizon Control: Training-Free Scoring via Empirical
Bayes (arXiv:2609.38424). The generator, the template and the score below
are this toy's own simple choices. They are not the paper's model.

Only the Python standard library is used, so nothing needs installing.
"""

import math
import random


def make_toy_graph(seed, n=400, k=8, d=4, homophily=0.9, mean_degree=10.0,
                   center_std=1.0, noise_std=0.35, n_ctx=12, n_ring=12,
                   ring_radius=1.7, ring_noise=0.3, ring_drop=0.7,
                   ring_p=0.8):
    """Build one synthetic attributed graph with two planted anomaly types.

    Normal nodes: a stochastic block model with k equal communities. Each
    node's features are its community center plus Gaussian noise. The
    target edge homophily (share of within-community edges) is `homophily`.

    Contextual anomalies (label 1): features copied from a normal node in a
    different community. They look ordinary globally but disagree with
    their neighbors.

    Ring anomalies (label 2): a small collusive group sharing one unusual
    feature vector. Most of their outside edges are dropped and they are
    densely linked to each other, so their neighbors look like them.

    Returns a dict with features x, adjacency sets adj, community ids comm
    and labels (0 normal, 1 contextual, 2 ring).
    """
    rng = random.Random(seed)
    comm = [i % k for i in range(n)]
    size = n // k
    p_in = homophily * mean_degree / (size - 1)
    p_out = (1.0 - homophily) * mean_degree / (n - size)
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if comm[i] == comm[j] else p_out
            if rng.random() < p:
                adj[i].add(j)
                adj[j].add(i)

    centers = [[rng.gauss(0.0, center_std) for _ in range(d)]
               for _ in range(k)]
    clean = [[centers[comm[i]][t] + rng.gauss(0.0, noise_std)
              for t in range(d)] for i in range(n)]
    x = [row[:] for row in clean]
    labels = [0] * n

    picked = rng.sample(range(n), n_ctx + n_ring)
    ctx_nodes = picked[:n_ctx]
    ring_nodes = picked[n_ctx:]
    picked_set = set(picked)

    # Contextual anomalies: borrow a normal node's features from another
    # community. Globally typical, locally out of place.
    for i in ctx_nodes:
        j = rng.randrange(n)
        while comm[j] == comm[i] or j in picked_set:
            j = rng.randrange(n)
        x[i] = clean[j][:]
        labels[i] = 1

    # Ring anomalies: one shared unusual vector, about ring_radius times
    # the typical distance of a normal node from the origin.
    direction = [rng.gauss(0.0, 1.0) for _ in range(d)]
    norm = math.sqrt(sum(u * u for u in direction))
    typical = math.sqrt(d * (center_std ** 2 + noise_std ** 2))
    v = [ring_radius * typical * u / norm for u in direction]
    ring_set = set(ring_nodes)
    for i in ring_nodes:
        x[i] = [v[t] + rng.gauss(0.0, ring_noise) for t in range(d)]
        labels[i] = 2
        for j in sorted(adj[i]):
            if j not in ring_set and rng.random() < ring_drop:
                adj[i].discard(j)
                adj[j].discard(i)
    for a in range(n_ring):
        for b in range(a + 1, n_ring):
            if rng.random() < ring_p:
                i, j = ring_nodes[a], ring_nodes[b]
                adj[i].add(j)
                adj[j].add(i)
    return {"x": x, "adj": adj, "comm": comm, "labels": labels}


def column_means(x):
    """Mean of each feature over all nodes."""
    n, d = len(x), len(x[0])
    return [sum(x[i][t] for i in range(n)) / n for t in range(d)]


def neighbor_means(x, adj):
    """One-hop neighbor mean of features. Isolated nodes get the global mean."""
    xbar = column_means(x)
    d = len(xbar)
    out = []
    for nbrs in adj:
        if nbrs:
            out.append([sum(x[j][t] for j in nbrs) / len(nbrs)
                        for t in range(d)])
        else:
            out.append(xbar[:])
    return out


def trust_scores(x, m, xbar, alpha):
    """Residual score under graph trust alpha (toy choice).

    Template t_i = alpha * m_i + (1 - alpha) * xbar. Residuals are scaled
    per feature by their root mean square over all nodes, then squared and
    summed. alpha = 0 ignores the graph. alpha = 1 fully trusts neighbors.
    No labels are used.
    """
    n, d = len(x), len(xbar)
    r = [[x[i][t] - (alpha * m[i][t] + (1.0 - alpha) * xbar[t])
          for t in range(d)] for i in range(n)]
    scale = []
    for t in range(d):
        ms = sum(r[i][t] ** 2 for i in range(n)) / n
        scale.append(math.sqrt(ms) if ms > 1e-12 else 1.0)
    return [sum((r[i][t] / scale[t]) ** 2 for t in range(d))
            for i in range(n)]


def auroc(pos, neg):
    """Area under the ROC curve via average ranks (ties count one half)."""
    allv = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    allv.sort(key=lambda t: t[0])
    n = len(allv)
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(allv[t][1] for t in range(i, j + 1))
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def edge_homophily(adj, comm, labels):
    """Share of edges between normal nodes that stay inside a community."""
    same = 0
    total = 0
    for i in range(len(adj)):
        if labels[i] != 0:
            continue
        for j in adj[i]:
            if j > i and labels[j] == 0:
                total += 1
                if comm[i] == comm[j]:
                    same += 1
    return same / total if total else 0.0
