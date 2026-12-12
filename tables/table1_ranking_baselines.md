**Core ranking methods and baselines**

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
