# Report figures and captions

The PDF files are vector graphics for the report. PNG files at 300 dpi are provided for preview.

## Figure 1 - Ranking sensitivity to the prefix weight

Files: `fig1_alpha_sweep.pdf` and `fig1_alpha_sweep.png`

Spearman rank correlation against negative perplexity for the prefix-capacity reweighting $S_a = S_0 + a\sum_l C_l q_l$ and its position-only control, over the frozen grid $a \in \{0, 0.25, 0.5, 1\}$. The dashed line is original NSC ($a = 0$). The band shifts exploratory 95\% paired-architecture bootstrap intervals for the difference from NSC by the observed NSC correlation (1,000 resamples). Every positive $a$ lowers correlation on the development and held-out final splits, so the development protocol selects $a = 0$. The vertical axis is zoomed.

Source: evaluation_summary.json (ranking); analysis_summary.json (paired_architecture_bootstrap)

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.95\textwidth]{figures/fig1_alpha_sweep.pdf}
    \caption{Spearman rank correlation against negative perplexity for the prefix-capacity reweighting $S_a = S_0 + a\sum_l C_l q_l$ and its position-only control, over the frozen grid $a \in \{0, 0.25, 0.5, 1\}$. The dashed line is original NSC ($a = 0$). The band shifts exploratory 95\% paired-architecture bootstrap intervals for the difference from NSC by the observed NSC correlation (1,000 resamples). Every positive $a$ lowers correlation on the development and held-out final splits, so the development protocol selects $a = 0$. The vertical axis is zoomed.}
    \label{fig:fig1}
\end{figure}
```

## Figure 2 - The score responds to layer order

Files: `fig2_mechanism_reorder.pdf` and `fig2_mechanism_reorder.png`

Structural sensitivity on 41 synthetic reorderings, which have no trained outcomes. The original NSC is invariant to these reorderings. At $a=1$, the prefix score responds to head-only reorderings while the position-only control is unchanged.

Source: mechanism_check.json (case_details)

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.95\textwidth]{figures/fig2_mechanism_reorder.pdf}
    \caption{Structural sensitivity on 41 synthetic reorderings, which have no trained outcomes. The original NSC is invariant to these reorderings. At $a=1$, the prefix score responds to head-only reorderings while the position-only control is unchanged.}
    \label{fig:fig2}
\end{figure}
```

## Figure 3 - NSC closely tracks reference compute

Files: `fig3_nsc_flops_collinearity.pdf` and `fig3_nsc_flops_collinearity.png`

Recorded perplexity and original NSC against reference FLOPs per token on both splits, coloured by hidden width. NSC and reference FLOPs have Spearman correlations of 0.9992 on development and 0.9996 on final. Reference FLOPs estimate dense operations per token.

Source: analysis_summary.json (architecture_profiles, resource_diagnostics)

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.95\textwidth]{figures/fig3_nsc_flops_collinearity.pdf}
    \caption{Recorded perplexity and original NSC against reference FLOPs per token on both splits, coloured by hidden width. NSC and reference FLOPs have Spearman correlations of 0.9992 on development and 0.9996 on final. Reference FLOPs estimate dense operations per token.}
    \label{fig:fig3}
\end{figure}
```

## Figure 4 - Budgeted architecture selection

Files: `fig4_selection_regret.pdf` and `fig4_selection_regret.png`

Finite-pool selection under total-parameter caps of 10M, 20M, 30M and 50M. The top row shows mean best selected PPL and the bottom row shows regret to the feasible oracle. Solid and dashed lines denote $k=1$ and $k=3$. The shaded band spans the 5th to 95th percentile of 200 fixed-seed random-selection trials.

Source: analysis_summary.json (splits.*.selection_cases)

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.95\textwidth]{figures/fig4_selection_regret.pdf}
    \caption{Finite-pool selection under total-parameter caps of 10M, 20M, 30M and 50M. The top row shows mean best selected PPL and the bottom row shows regret to the feasible oracle. Solid and dashed lines denote $k=1$ and $k=3$. The shaded band spans the 5th to 95th percentile of 200 fixed-seed random-selection trials.}
    \label{fig:fig4}
\end{figure}
```
