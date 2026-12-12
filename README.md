# Structural Sensitivity and Predictive Utility of NSC Reweighting

CS5491 Course Project (2026/27 Semester A)

Xiaoyang Yu (72655540), Guanqi Shao (72655921), Weihan Yi (72655496)

## Project summary

This project tests whether prefix-capacity reweighting of Neural Spectral Capacity (NSC) improves training-free Transformer architecture ranking beyond layer position and model size. We use the course archive of 200 GPT-2 / Transformer-XL configurations, with 100 development architectures and 100 held-out final architectures. Each architecture has a recorded perplexity outcome. We do not train models or require a GPU.

The development-only rule selects `alpha=0`, which recovers original NSC. Every tested positive prefix weight lowers global ranking correlation on both splits. The report also evaluates synthetic layer reorderings and finite-pool architecture selection under parameter caps. Full methods, results, limitations, and supplementary diagnostics are in [EVALUATION.md](EVALUATION.md).

## Environment

Use Python 3.10. The committed environment was tested with Python 3.10.20, Matplotlib 3.10.9, and SciPy 1.15.3.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the report

Run the commands from the repository root in this order.

```bash
python nsc-starter/check_starter.py
python experiments/select_alpha.py
python experiments/dataset.py
python experiments/mechanism.py
python experiments/evaluate_all.py
python experiments/analyze.py
python experiments/plot_figures.py
python experiments/make_tables.py
```

The pipeline uses the committed benchmark and recorded outcomes. It does not download a dataset, access credentials, or train a model.

| Step | Expected output | Typical CPU time |
| --- | --- | ---: |
| Starter checks | `PASS`, including benchmark hashes and numerical identities | under 1 s |
| Development selection | Frozen `alpha=0.0` verified without changing the scorer | under 1 s |
| Data preparation | `experiments/data/benchmark_manifest.json` and `counterfactuals.json` | under 1 s |
| Mechanism check | `PASS` on 41 synthetic reorder cases | under 1 s |
| Evaluation | Development and final results in `experiments/data/evaluation_summary.json` and `results/`. The official-evaluator cross-check passes | about 20 s |
| Analysis | `experiments/data/analysis_summary.json` with selection, controls, bootstrap, and failure diagnostics | about 5 s |
| Core report figures | Four PNG/PDF figures and captions in `figures/` | about 4 s |
| Core report tables | Three Markdown/LaTeX/CSV tables and captions in `tables/` | under 1 s |

The complete pipeline takes about **31 seconds** on the tested machine, excluding package installation. Evaluation time varies with hardware.

## Report figures and tables

### Figures

- Figure 1. Prefix-weight sensitivity across the tested grid. [PDF](figures/fig1_alpha_sweep.pdf)
- Figure 2. Score changes under synthetic layer reorderings. [PDF](figures/fig2_mechanism_reorder.pdf)
- Figure 3. NSC and recorded perplexity against reference FLOPs. [PDF](figures/fig3_nsc_flops_collinearity.pdf)
- Figure 4. Budgeted architecture selection and regret. [PDF](figures/fig4_selection_regret.pdf)

### Tables

- Table 1. Core ranking results on both splits. [Markdown](tables/table1_ranking_baselines.md)
- Table 2. Benchmark splits, restricted pairs and feasible-pool sizes. [Markdown](tables/table2_benchmark_panel.md)
- Table 3. Selected PPL, regret, and random-trial SD across all caps and shortlist sizes. [Markdown](tables/table3_budget_selection.md)

To render from the committed results before rerunning evaluation, use these commands.

```bash
python experiments/plot_figures.py --out-dir results/report-figures
python experiments/make_tables.py --out-dir results/report-tables
```

## Repository contents

- The baseline, student scorer, official evaluator, and benchmark provenance. [`nsc-starter/`](nsc-starter/)
- The data preparation, development selection, evaluation, analysis, and rendering scripts. [`experiments/`](experiments/)
- Committed experiment results and diagnostics. [`experiments/data/`](experiments/data/)
- Figure captions and LaTeX snippets. [Figure captions](figures/FIGURE_CAPTIONS.md) · [Table captions](tables/TABLES.md)

The benchmark data is included in the repository and totals about 250 KB. No model weights or external data are required. Function and module documentation is included in the Python source files.
