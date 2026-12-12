# Report tables and captions

Generated from the committed result snapshots in `experiments/data/`. Full protocol, results and supplementary diagnostics are in [EVALUATION.md](../EVALUATION.md).

## Table 1 - Core ranking methods and baselines

Spearman $\rho$ and Kendall $\tau_b$ against negative perplexity over all pairs, plus the size-controlled restricted $\tau_b$ (same hidden width, total-parameter ratio $\min/\max \geq 0.90$), on both splits. The selected score is original NSC because development selection chose $\alpha=0$. The positive-weight rows compare the prefix and position-only scores at $\alpha=1$. Reference FLOPs has one development score-tied pair. Both splits have distinct outcomes.

| Method | dev $\rho$ | dev $\tau_b$ | dev restr. $\tau_b$ | final $\rho$ | final $\tau_b$ | final restr. $\tau_b$ |
|---|---|---|---|---|---|---|
| NSC / selected score ($\alpha=0$) | 0.969745 | 0.861414 | 0.622222 | 0.965941 | 0.843232 | 0.329730 |
| position example | 0.970069 | 0.865051 | 0.622222 | 0.968977 | 0.853333 | 0.318919 |
| prefix ($\alpha=1$) | 0.963432 | 0.850505 | 0.633333 | 0.961224 | 0.833939 | 0.297297 |
| position control ($\alpha=1$) | 0.963900 | 0.850505 | 0.622222 | 0.961608 | 0.834343 | 0.308108 |
| reported parameters | 0.727873 | 0.575758 | 0.133333 | 0.741854 | 0.589495 | 0.275676 |
| reference FLOPs | 0.967948 | 0.858471 | 0.622222 | 0.965101 | 0.842424 | 0.329730 |

- Figure 1 shows all tested weights. At the frozen $\alpha=0$, the student score, ablation and position-only control coincide with original NSC.
- Table 2 gives the counts of overlapping restricted pairs.

```latex
\begin{table}[t]
\centering
\small
\caption{Spearman $\rho$ and Kendall $\tau_b$ against negative perplexity over all pairs, plus the size-controlled restricted $\tau_b$ (same hidden width, total-parameter ratio $\min/\max \geq 0.90$), on both splits. The selected score is original NSC because development selection chose $\alpha=0$. The positive-weight rows compare the prefix and position-only scores at $\alpha=1$. Reference FLOPs has one development score-tied pair. Both splits have distinct outcomes.}
\label{tab:table1}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\toprule
Method & dev $\rho$ & dev $\tau_b$ & dev restr. $\tau_b$ & final $\rho$ & final $\tau_b$ & final restr. $\tau_b$ \\
\midrule
NSC / selected score ($\alpha=0$) & 0.969745 & 0.861414 & 0.622222 & 0.965941 & 0.843232 & 0.329730 \\
position example & 0.970069 & 0.865051 & 0.622222 & 0.968977 & 0.853333 & 0.318919 \\
prefix ($\alpha=1$) & 0.963432 & 0.850505 & 0.633333 & 0.961224 & 0.833939 & 0.297297 \\
position control ($\alpha=1$) & 0.963900 & 0.850505 & 0.622222 & 0.961608 & 0.834343 & 0.308108 \\
reported parameters & 0.727873 & 0.575758 & 0.133333 & 0.741854 & 0.589495 & 0.275676 \\
reference FLOPs & 0.967948 & 0.858471 & 0.622222 & 0.965101 & 0.842424 & 0.329730 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 2 - Benchmark panel and split summary

The archived GPT-2 / Transformer-XL-style panel contains 200 architectures, split into disjoint development and final architecture sets. Restricted pairs use the same-width and total-parameter ratio rule $\min/\max \geq 0.90$. Pool counts are listed for the 10M/20M/30M/50M total-parameter caps. The final split holds out architectures within the same archive.

| Split | Architectures | Restricted pairs | Pools | Outcome |
|---|---|---|---|---|
| development | 100 | 180 | 24/65/83/96 | Validation PPL |
| final | 100 | 185 | 25/57/79/96 | Test PPL |

- Each architecture has one recorded outcome. Training seeds, tokens and hardware metadata are unavailable.

```latex
\begin{table}[t]
\centering
\small
\caption{The archived GPT-2 / Transformer-XL-style panel contains 200 architectures, split into disjoint development and final architecture sets. Restricted pairs use the same-width and total-parameter ratio rule $\min/\max \geq 0.90$. Pool counts are listed for the 10M/20M/30M/50M total-parameter caps. The final split holds out architectures within the same archive.}
\label{tab:table2}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrl}
\toprule
Split & Architectures & Restricted pairs & Pools & Outcome \\
\midrule
development & 100 & 180 & 24/65/83/96 & Validation PPL \\
final & 100 & 185 & 25/57/79/96 & Test PPL \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 3 - Budgeted architecture selection on both splits

For each split and total-parameter cap / shortlist-size pair ($k$), each method cell reports mean best selected PPL / regret to the feasible-pool oracle. The random cell adds the standard deviation of selected PPL over 200 fixed-seed trials in parentheses. Scorer ties use the same trial count. The frozen score is original NSC ($\alpha=0$).

| Split | Cap M / $k$ | NSC | Pos. | Params | FLOPs | Random |
|---|---|---|---|---|---|---|
| dev | 10/1 | 39.542/1.941 | 37.601/0.000 | 37.601/0.000 | 39.542/1.941 | 50.886/13.285 (10.887) |
| dev | 10/3 | 37.601/0.000 | 37.601/0.000 | 37.601/0.000 | 37.601/0.000 | 41.506/3.905 (4.348) |
| dev | 20/1 | 33.129/3.175 | 33.129/3.175 | 32.447/2.493 | 33.129/3.175 | 47.179/17.225 (11.826) |
| dev | 20/3 | 30.519/0.565 | 30.519/0.565 | 29.954/0.000 | 30.519/0.565 | 36.169/6.215 (4.644) |
| dev | 30/1 | 30.072/1.806 | 30.072/1.806 | 30.072/1.806 | 30.072/1.806 | 44.512/16.246 (12.426) |
| dev | 30/3 | 28.351/0.085 | 28.351/0.085 | 29.340/1.075 | 28.266/0.000 | 34.453/6.187 (6.056) |
| dev | 50/1 | 26.016/0.089 | 26.016/0.089 | 26.016/0.089 | 26.016/0.089 | 41.322/15.395 (12.685) |
| dev | 50/3 | 26.016/0.089 | 26.016/0.089 | 26.016/0.089 | 26.016/0.089 | 31.970/6.043 (5.832) |
| final | 10/1 | 38.486/0.000 | 38.486/0.000 | 42.207/3.722 | 38.486/0.000 | 50.662/12.177 (9.251) |
| final | 10/3 | 38.486/0.000 | 38.486/0.000 | 42.207/3.722 | 38.486/0.000 | 42.457/3.971 (4.138) |
| final | 20/1 | 33.320/1.136 | 33.320/1.136 | 40.626/8.442 | 33.320/1.136 | 47.547/15.363 (10.544) |
| final | 20/3 | 33.034/0.850 | 33.034/0.850 | 33.677/1.494 | 33.034/0.850 | 38.476/6.292 (5.025) |
| final | 30/1 | 30.805/1.621 | 30.805/1.621 | 29.185/0.000 | 30.805/1.621 | 44.717/15.533 (10.764) |
| final | 30/3 | 29.956/0.772 | 29.956/0.772 | 29.185/0.000 | 29.956/0.772 | 35.115/5.930 (5.551) |
| final | 50/1 | 27.665/1.372 | 27.665/1.372 | 27.423/1.130 | 27.665/1.372 | 41.653/15.359 (11.250) |
| final | 50/3 | 27.623/1.329 | 27.623/1.329 | 27.423/1.130 | 27.623/1.329 | 32.138/5.845 (5.672) |

```latex
\begin{table}[t]
\centering
\small
\caption{For each split and total-parameter cap / shortlist-size pair ($k$), each method cell reports mean best selected PPL / regret to the feasible-pool oracle. The random cell adds the standard deviation of selected PPL over 200 fixed-seed trials in parentheses. Scorer ties use the same trial count. The frozen score is original NSC ($\alpha=0$).}
\label{tab:table3}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\toprule
Split & Cap M / $k$ & NSC & Pos. & Params & FLOPs & Random \\
\midrule
dev & 10/1 & 39.542/1.941 & 37.601/0.000 & 37.601/0.000 & 39.542/1.941 & 50.886/13.285 (10.887) \\
dev & 10/3 & 37.601/0.000 & 37.601/0.000 & 37.601/0.000 & 37.601/0.000 & 41.506/3.905 (4.348) \\
dev & 20/1 & 33.129/3.175 & 33.129/3.175 & 32.447/2.493 & 33.129/3.175 & 47.179/17.225 (11.826) \\
dev & 20/3 & 30.519/0.565 & 30.519/0.565 & 29.954/0.000 & 30.519/0.565 & 36.169/6.215 (4.644) \\
dev & 30/1 & 30.072/1.806 & 30.072/1.806 & 30.072/1.806 & 30.072/1.806 & 44.512/16.246 (12.426) \\
dev & 30/3 & 28.351/0.085 & 28.351/0.085 & 29.340/1.075 & 28.266/0.000 & 34.453/6.187 (6.056) \\
dev & 50/1 & 26.016/0.089 & 26.016/0.089 & 26.016/0.089 & 26.016/0.089 & 41.322/15.395 (12.685) \\
dev & 50/3 & 26.016/0.089 & 26.016/0.089 & 26.016/0.089 & 26.016/0.089 & 31.970/6.043 (5.832) \\
final & 10/1 & 38.486/0.000 & 38.486/0.000 & 42.207/3.722 & 38.486/0.000 & 50.662/12.177 (9.251) \\
final & 10/3 & 38.486/0.000 & 38.486/0.000 & 42.207/3.722 & 38.486/0.000 & 42.457/3.971 (4.138) \\
final & 20/1 & 33.320/1.136 & 33.320/1.136 & 40.626/8.442 & 33.320/1.136 & 47.547/15.363 (10.544) \\
final & 20/3 & 33.034/0.850 & 33.034/0.850 & 33.677/1.494 & 33.034/0.850 & 38.476/6.292 (5.025) \\
final & 30/1 & 30.805/1.621 & 30.805/1.621 & 29.185/0.000 & 30.805/1.621 & 44.717/15.533 (10.764) \\
final & 30/3 & 29.956/0.772 & 29.956/0.772 & 29.185/0.000 & 29.956/0.772 & 35.115/5.930 (5.551) \\
final & 50/1 & 27.665/1.372 & 27.665/1.372 & 27.423/1.130 & 27.665/1.372 & 41.653/15.359 (11.250) \\
final & 50/3 & 27.623/1.329 & 27.623/1.329 & 27.423/1.130 & 27.623/1.329 & 32.138/5.845 (5.672) \\
\bottomrule
\end{tabular}
\end{table}
```
