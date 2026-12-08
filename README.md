# How Much to Trust the Graph When Scoring Anomalies

A pure Python sweep on synthetic graphs showing how the weight a node's normal template puts on its neighbors changes which planted anomalies rank high.

Inspired by Xu et al., Graph Anomaly Detection as Finite-Horizon Control: Training-Free Scoring via Empirical Bayes (arXiv:2609.38424). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/graph-trust-toy-sweep-8424/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Contextual AUROC, no graph trust, homophily 0.9 | 0.514 |
| Contextual AUROC, full graph trust, homophily 0.9 | 0.98 |
| Ring AUROC, no graph trust, homophily 0.9 | 0.998 |
| Ring AUROC, full graph trust, homophily 0.9 | 0.671 |
| Best graph trust (alpha), homophily 0.9 | 0.6 |
| Best graph trust (alpha), homophily 0.6 | 0.5 |
| Best graph trust (alpha), homophily 0.3 | 0.0 |
| Combined AUROC at best alpha, homophily 0.9 | 0.932 |
| Combined AUROC at best alpha, homophily 0.3 | 0.708 |
| Nodes per graph (count) | 400 |
| Random seeds per setting (count) | 5 |
| Tool used to draw the figure | stdlib-png |

- In this toy run at target homophily 0.9, contextual anomalies were hard to spot with no graph trust (AUROC 0.514 at alpha=0) but easy with full trust (AUROC 0.980 at alpha=1).
- Ring anomalies at the same homophily went the other way, with AUROC 0.998 at alpha=0 falling to 0.671 at alpha=1.
- With both anomaly types scored together at homophily 0.9, a middle setting worked best (alpha 0.6, AUROC 0.932), above both no trust (0.756) and full trust (0.826).
- As measured homophily fell, the best alpha moved down, from 0.6 at 0.90 to 0.5 at 0.60 and 0.0 at 0.30.
- At homophily 0.3, full trust hurt ranking a lot, with combined AUROC 0.433 at alpha=1 compared with 0.708 at alpha=0.

## Limits

- This is a toy illustration on synthetic stochastic block model graphs (400 nodes, 5 seeds per setting) that the code generates. It is not the paper's data.
- It uses one simple label-free template score and two hand-planted anomaly types. It is not a test of the paper's method and says nothing about the paper's results.
- Only three homophily levels and a few seeds were tried, so the exact best alpha values could shift with other settings.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
