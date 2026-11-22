# Structural Sensitivity and Predictive Utility of NSC Reweighting

CS5491 Course Project (2026/27 Semester A)

Xiaoyang Yu (72655540), Guanqi Shao (72655921), Weihan Yi (72655496)

We test whether prefix-capacity reweighting of Neural Spectral Capacity (NSC) improves training-free Transformer architecture ranking beyond layer position and model size. We evaluate against recorded perplexities for 200 GPT-2 / Transformer-XL configurations (100 development, 100 held-out final). No model training or GPU is needed. See [EVALUATION.md](EVALUATION.md) for the method, protocol and results.

## Setup and reproduction

Use **Python 3.10** (tested on 3.10.20). Run from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the full pipeline in order:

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

| Step | Expected output | Typical CPU time |
|---|---|---:|
| Check data | Numerical checks and benchmark SHA-256 checksums pass | <1 s |
| Select alpha | Development sweep verifies the frozen choice `alpha=0.0` | <1 s |
| Prepare data | Benchmark manifest and 41 synthetic cases in `experiments/data/` | <1 s |
| Check mechanism | `PASS` and `experiments/data/mechanism_check.json` | <1 s |
| Evaluate | `experiments/data/evaluation_summary.json` and both splits' official and extended results in `results/`; evaluator cross-check passes | ~20 s |
| Analyze | `experiments/data/analysis_summary.json` with controls, bootstrap and selection diagnostics; SciPy checks pass | ~5 s |
| Plot | 7 figures in PNG and PDF, plus captions in `figures/` | ~6 s |
| Make tables | 11 tables in Markdown, LaTeX and CSV, plus an index in `tables/` | <1 s |

The full run takes about **31 seconds** on the test machine, excluding dependency installation. It refreshes generated outputs; scoring times vary by machine. To regenerate only report graphics and tables with the original recorded timings, run these commands after setup in a checkout where the saved results have not been overwritten:

```bash
python experiments/plot_figures.py --out-dir results/report-figures
python experiments/make_tables.py --out-dir results/report-tables
```

## Repository contents

- [`nsc-starter/`](nsc-starter/): baseline, scorer (`student_score.py`), evaluator and bundled benchmark with [provenance and checksums](nsc-starter/data/provenance.json).
- [`experiments/`](experiments/): data preparation, development-only selection, evaluation, analysis and rendering scripts; saved results are in `experiments/data/`.
- [`figures/`](figures/) and [`tables/`](tables/): report graphics, tables and captions.

All experiment data is included (about 250 KB of raw benchmark files). No external dataset, model weights or credentials are needed.
