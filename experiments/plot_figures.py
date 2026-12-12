#!/usr/bin/env python3
"""Render the four report figures from committed experiment result tables.

The figures use only snapshots under ``experiments/data/``. They do not tune
parameters or read label files. Python 3.10 and Matplotlib are required.

Run from the repository root::

    python experiments/plot_figures.py
    python experiments/plot_figures.py --only fig1 fig4
    python experiments/plot_figures.py --out-dir build/figures
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render on machines without a display.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
DEFAULT_OUT = ROOT / "figures"

P = {
    "ink": "#333333",
    "ink_soft": "#1F2937",
    "blue": "#2563EB",
    "green": "#10B981",
    "green_lt": "#34D399",
    "purple": "#7C3AED",
    "orange": "#EA580C",
    "grey": "#9CA3AF",
    "grey_lt": "#E5E7EB",
    "white": "#FFFFFF",
}

SERIF = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
         "DejaVu Serif"]

def apply_style(dpi: int) -> None:
    """Global rcParams: print-friendly, serif, thin borders, no decoration."""
    plt.rcParams.update({
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": P["ink"],
        "axes.labelcolor": P["ink"],
        "axes.titlecolor": P["ink"],
        "text.color": P["ink"],
        "xtick.color": P["ink"],
        "ytick.color": P["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "figure.facecolor": P["white"],
        "axes.facecolor": P["white"],
        "savefig.facecolor": P["white"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "grid.color": P["grey_lt"],
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 1.9,
        "legend.columnspacing": 1.4,
        "legend.handletextpad": 0.6,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    })

def font_note() -> str:
    """Report which serif font matplotlib will actually use."""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    if "Times New Roman" in available:
        return "Times New Roman"
    for name in ("Times", "Liberation Serif", "Nimbus Roman"):
        if name in available:
            return name
    return "DejaVu Serif (Times New Roman not installed)"

def load(data_dir: Path, name: str) -> dict:
    """Load a JSON result table from the selected experiment data directory."""
    with (data_dir / name).open(encoding="utf-8") as handle:
        return json.load(handle)

def panel_title(ax, title: str, subtitle: str = "") -> None:
    """Two-line panel heading.  A single text object, so it can never overlap."""
    if subtitle:
        ax.set_title(f"{title}\n{subtitle}", fontsize=8.6, pad=5,
                     linespacing=1.35)
    else:
        ax.set_title(title, fontsize=9.0, pad=5)

def despine(ax) -> None:
    """Hide the top and right axis borders for a lighter plot frame."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

def note(ax, text: str, loc: str = "lower left", size: float = 7.0) -> None:
    """Small grey boxed note inside an axes."""
    positions = {"lower left": (0.03, 0.03, "left", "bottom"),
                 "upper left": (0.03, 0.97, "left", "top"),
                 "lower right": (0.97, 0.03, "right", "bottom"),
                 "upper right": (0.97, 0.97, "right", "top")}
    x, y, ha, va = positions[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size,
            color=P["ink_soft"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=P["white"],
                      edgecolor=P["grey_lt"], alpha=0.92))

def weighted_quantile(pairs, q: float):
    """Quantile of a discrete distribution given as (value, weight) pairs."""
    items = sorted(pairs)
    total = sum(w for _, w in items)
    if total <= 0:
        return None
    target = q * total
    cumulative = 0.0
    for value, weight in items:
        cumulative += weight
        if cumulative >= target:
            return value
    return items[-1][0]

def spearman(x, y):
    """Spearman rho with average ranks (same convention as the harness)."""
    sys.path.insert(0, str(ROOT / "nsc-starter"))
    try:
        import evaluate as harness  # noqa: WPS433 (local import on purpose)
    finally:
        sys.path.pop(0)
    return harness.correlation(harness.ranks([float(v) for v in x]),
                               harness.ranks([float(v) for v in y]))

def rho_label(value) -> str:
    """Format a displayed correlation, including unavailable values."""
    return "n/a" if value is None else f"{value:.4f}"

def save(fig, stem: str, out_dir: Path, formats, dpi: int) -> list:
    """Write the figure as PNG (raster, for preview) and PDF (vector, print).

    Suppress PDF timestamps so they do not introduce differences between
    runs that use the same inputs, rendering libraries and fonts.
    """
    written = []
    metadata = {"Creator": "experiments/plot_figures.py", "Producer": "matplotlib",
                "CreationDate": None, "ModDate": None}
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        if fmt == "pdf":
            fig.savefig(path, format=fmt, metadata=metadata)
        else:
            fig.savefig(path, format=fmt, dpi=dpi)
        written.append(path)
    return written

ALPHAS = (0.0, 0.25, 0.5, 1.0)

def fig1_alpha_sweep(ev, an, mc):
    """Spearman rho against the alpha grid, with paired-bootstrap intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.80, bottom=0.24)
    for ax, split, subtitle in zip(
            axes,
            ("development", "final"),
            ("Development split (validation PPL)",
             "Final split (test PPL, held out)")):
        ranking = ev["ranking"][split]
        nsc = ranking["original_nsc"]["spearman_rho"]
        boot = an["splits"][split]["paired_architecture_bootstrap"]

        prefix, position = [], []
        prefix_lo, prefix_hi = [], []
        for alpha in ALPHAS:
            if alpha == 0.0:
                prefix.append(nsc)
                position.append(nsc)
                prefix_lo.append(nsc)
                prefix_hi.append(nsc)
                continue
            rho_p = ranking[f"sensitivity_a{alpha}"]["spearman_rho"]
            rho_c = ranking[f"position_control_a{alpha}"]["spearman_rho"]
            prefix.append(rho_p)
            position.append(rho_c)
            # CI of (prefix - nsc) shifted onto the prefix score.
            ci = boot.get(f"sensitivity_a{alpha} minus original_nsc", {}).get("ci95")
            prefix_lo.append(nsc + ci[0] if ci else rho_p)
            prefix_hi.append(nsc + ci[1] if ci else rho_p)

        xs = list(range(len(ALPHAS)))
        ax.axhline(nsc, color=P["ink"], linestyle="--", linewidth=1.1, zorder=1)
        ax.fill_between(xs, prefix_lo, prefix_hi, color=P["blue"], alpha=0.15,
                        linewidth=0, zorder=2)
        ax.plot(xs, position, color=P["purple"], marker="s", linestyle="--",
                zorder=3, label="position-only control")
        ax.plot(xs, prefix, color=P["blue"], marker="o", zorder=4,
                label="prefix reweighting (ours)")
        ax.plot([0], [nsc], marker="o", markersize=8.0, markerfacecolor="none",
                markeredgecolor=P["ink"], markeredgewidth=1.1, zorder=5)
        ax.axvline(0, color=P["grey"], linewidth=0.9, linestyle=":", zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{a:g}" for a in ALPHAS])
        ax.set_xlabel("prefix weight $\\alpha$")
        ax.set_xlim(-0.30, len(ALPHAS) - 0.40)
        ax.grid(axis="y", alpha=0.55)
        ax.set_axisbelow(True)
        despine(ax)
        panel_title(ax, subtitle, "y-axis zoomed")
        note(ax, f"selected $\\alpha = 0$\n$\\rho$ = {nsc:.4f}", "lower left")

    axes[0].set_ylabel("Spearman $\\rho$ vs negative PPL")
    handles = [
        Line2D([], [], color=P["blue"], marker="o", label="prefix reweighting (ours)"),
        Line2D([], [], color=P["purple"], marker="s", linestyle="--",
               label="position-only control"),
        Line2D([], [], color=P["ink"], linestyle="--", label="original NSC ($\\alpha = 0$)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.012))
    return fig

FAMILY_ORDER = ["toy_pair", "ffn_reversed_fixed_heads", "ffn_rotated_fixed_heads",
                "uniform_heads_ffn_reversed", "both_reversed",
                "heads_reversed_fixed_ffn"]

FAMILY_LABELS = {
    "toy_pair": "toy pair (given)",
    "ffn_reversed_fixed_heads": "FFN reversed, fixed heads",
    "ffn_rotated_fixed_heads": "FFN rotated, fixed heads",
    "uniform_heads_ffn_reversed": "FFN reversed, uniform heads",
    "both_reversed": "heads and FFN reversed",
    "heads_reversed_fixed_ffn": "heads only, fixed FFN",
}

def _abs_delta(entry, key):
    """Return the plotted absolute delta at alpha=1, defaulting to zero if absent."""
    values = entry.get(key) or {}
    value = values.get("1.0")
    return 0.0 if value is None else abs(float(value))

def fig2_mechanism(ev, an, mc):
    """Structural sensitivity on the 41 synthetic reorderings."""
    cases = mc["case_details"]
    families = [f for f in FAMILY_ORDER
                if any(c["family"] == f for c in cases)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.34, top=0.86, bottom=0.26)

    series = (("ours_delta", P["blue"], "prefix reweighting ($\\alpha = 1$)"),
              ("position_control_delta", P["purple"],
               "position-only control ($\\alpha = 1$)"))

    # ---- panel (a): largest |delta| per family -------------------------
    ax = axes[0]
    ys = list(range(len(families)))
    height = 0.36
    largest = 0.0
    for offset, (key, colour, _label) in enumerate(series):
        values = [max((_abs_delta(c, key) for c in cases
                       if c["family"] == family), default=0.0)
                  for family in families]
        largest = max(largest, max(values))
        ax.barh([y + (0.5 - offset) * height for y in ys], values,
                height=height * 0.94, color=colour, zorder=2,
                edgecolor=P["white"], linewidth=0.4)
        for y, value in zip(ys, values):
            ax.text(value + largest * 0.012, y + (0.5 - offset) * height,
                    f"{value:.2f}", va="center", ha="left", fontsize=6.6,
                    color=P["ink_soft"])
    ax.set_yticks(ys)
    ax.set_yticklabels([FAMILY_LABELS[f] for f in families])
    ax.set_ylim(len(families) - 0.4, -0.6)
    ax.set_xlim(0, largest * 1.22)
    ax.set_xlabel("$|\\Delta\\,$ score$|$ at $\\alpha = 1$")
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    despine(ax)
    panel_title(ax, "Largest reorder effect per family",
                "synthetic reorderings, no trained outcomes")

    # ---- panel (b): head-only cases ------------------------------------
    ax = axes[1]
    head_cases = sorted((c for c in cases
                          if c["family"] == "heads_reversed_fixed_ffn"),
                         key=lambda c: c["case_id"])
    xs = list(range(len(head_cases)))
    ours = [_abs_delta(c, "ours_delta") for c in head_cases]
    pos = [_abs_delta(c, "position_control_delta") for c in head_cases]
    ax.bar([x - 0.19 for x in xs], ours, width=0.36, color=P["blue"], zorder=2,
           edgecolor=P["white"], linewidth=0.4)
    ax.bar([x + 0.19 for x in xs], pos, width=0.36, color=P["purple"], zorder=2,
           edgecolor=P["white"], linewidth=0.4)
    for x, value in zip(xs, ours):
        ax.text(x - 0.19, value, f"{value:.2f}", ha="center", va="bottom",
                fontsize=6.4, color=P["ink_soft"])
    ax.set_xticks(xs)
    ax.set_xticklabels([c["case_id"].split("__")[0].replace("config_", "")
                        for c in head_cases], rotation=45, ha="right",
                       fontsize=6.6)
    ax.set_xlabel("source architecture (heads reversed)")
    ax.set_ylabel("$|\\Delta\\,$ score$|$")
    ax.set_ylim(0, max(ours) * 1.34)
    ax.grid(axis="y", alpha=0.55)
    ax.set_axisbelow(True)
    despine(ax)
    panel_title(ax, "Head-only reorderings",
                "prefix responds; the positional control cannot")
    ax.annotate("positional control\nis exactly 0", xy=(0.19, 0.0),
                xytext=(0.34, 0.62), textcoords="axes fraction", fontsize=7.0,
                color=P["purple"], ha="left",
                arrowprops=dict(arrowstyle="->", color=P["purple"], lw=0.9))

    handles = [Line2D([], [], color=colour, lw=6, label=label)
               for _key, colour, label in series]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.005))
    fig.text(0.5, 0.10,
             f"The original NSC changes by exactly 0 on all {mc['cases']} "
             "cases: its layer terms are separable and summed.",
             ha="center", va="bottom", fontsize=7.2, color=P["ink_soft"])
    return fig

WIDTH_COLOURS = {64: P["green_lt"], 128: P["blue"], 256: P["purple"],
                 512: P["orange"]}

WIDTH_MARKERS = {64: "o", 128: "s", 256: "^", 512: "D"}

def fig3_collinearity(ev, an, mc):
    """Compare recorded outcomes and original NSC with reference FLOPs."""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    fig.subplots_adjust(wspace=0.28, hspace=0.55, top=0.90, bottom=0.14,
                        left=0.10, right=0.98)
    for row, split in enumerate(("development", "final")):
        profiles = an["splits"][split]["architecture_profiles"]
        ids = sorted(profiles)
        flops = [profiles[i]["reference_flops_per_token"] for i in ids]
        ppl = [profiles[i]["recorded_ppl"] for i in ids]
        nsc = [profiles[i]["original_nsc"] for i in ids]
        widths = sorted({profiles[i]["d_model"] for i in ids})

        for col, (values, ylabel, logy, name) in enumerate((
                (ppl, "perplexity", False, "Perplexity vs compute"),
                (nsc, "original NSC score", True, "NSC score vs compute"))):
            ax = axes[row][col]
            for width in widths:
                keep = [k for k, i in enumerate(ids)
                        if profiles[i]["d_model"] == width]
                ax.scatter([flops[k] for k in keep], [values[k] for k in keep],
                           s=15, marker=WIDTH_MARKERS[width],
                           color=WIDTH_COLOURS[width], alpha=0.80,
                           edgecolors=P["white"], linewidths=0.3, zorder=3,
                           label=f"$d$ = {width}")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("reference FLOPs per token")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.55)
            ax.set_axisbelow(True)
            despine(ax)
            if logy:
                stat = f"$\\rho$ = {rho_label(spearman(flops, values))}"
            else:
                stat = (f"$\\rho$($-$PPL, FLOPs) = "
                        f"{rho_label(spearman(flops, [-v for v in values]))}")
            panel_title(ax, f"{name} ({split})", stat)
        axes[row][0].text(
            0.03, 0.03,
            f"$\\rho$(NSC, FLOPs) = {rho_label(spearman(flops, nsc))}\n"
            f"$\\rho$(NSC, $-$PPL) = "
            f"{rho_label(spearman(nsc, [-v for v in ppl]))}",
            transform=axes[row][0].transAxes, fontsize=6.8,
            color=P["ink_soft"], va="bottom", zorder=6,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=P["white"],
                      edgecolor=P["grey_lt"], alpha=0.92))
    handles = [Line2D([], [], color=WIDTH_COLOURS[w], marker=WIDTH_MARKERS[w],
                      markersize=4.6, linestyle="none", label=f"$d$ = {w}")
               for w in sorted(WIDTH_COLOURS)]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.015))
    fig.suptitle("Recorded perplexity and original NSC vs reference FLOPs",
                 y=0.985, fontsize=9.4)
    return fig

SELECT_METHODS = [
    ("original_nsc", "NSC / selected score", P["ink"], "o"),
    ("sensitivity_a0.25", "prefix $\\alpha = 0.25$", P["blue"], "s"),
    ("position_example", "position example (given)", P["purple"], "^"),
    ("reported_parameters", "reported parameters", P["green"], "D"),
]

CAPS = (10_000_000, 20_000_000, 30_000_000, 50_000_000)

def _selection_index(cases):
    """Index budget-selection cases by parameter cap and shortlist size."""
    return {(case["parameter_cap"], case["k"]): case for case in cases}

def fig4_selection(ev, an, mc):
    """Best selected PPL and regret under the 10/20/30/50M parameter caps."""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True)
    fig.subplots_adjust(wspace=0.24, hspace=0.42, top=0.90, bottom=0.22,
                        left=0.11, right=0.98)
    for row, (metric, ylabel) in enumerate((
            ("mean_best_ppl", "mean best selected PPL"),
            ("mean_regret", "mean regret to best feasible"))):
        for col, split in enumerate(("development", "final")):
            ax = axes[row][col]
            index = _selection_index(an["splits"][split]["selection_cases"])
            xs = [c / 1e6 for c in CAPS]
            for k in (1, 3):
                style = "-" if k == 1 else "--"
                oracle = [index[(cap, k)]["oracle_ppl"] for cap in CAPS]
                if row == 0:
                    ax.step(xs, oracle, where="post", color=P["ink"],
                            linestyle=(0, (5, 2)), linewidth=1.2, zorder=1)
                else:
                    ax.axhline(0.0, color=P["ink"], linestyle=(0, (5, 2)),
                               linewidth=1.2, zorder=1)
                for key, _label, colour, marker in SELECT_METHODS:
                    values = [index[(cap, k)]["methods"][key][metric]
                              for cap in CAPS]
                    ax.plot(xs, values, color=colour, linestyle=style,
                            marker=marker, markersize=4.2, zorder=4)
                # random selection: 5-95% band from the recorded 200 trials
                lower, upper, median = [], [], []
                for cap in CAPS:
                    case = index[(cap, k)]
                    dist = [(entry["ppl"], entry["trials"]) for entry in
                            case["methods"]["random"]["best_ppl_distribution"]]
                    lower.append(weighted_quantile(dist, 0.05))
                    upper.append(weighted_quantile(dist, 0.95))
                    median.append(weighted_quantile(dist, 0.50))
                if row == 0:
                    ax.fill_between(xs, lower, upper, color=P["orange"],
                                    alpha=0.16, linewidth=0, zorder=2)
                    ax.plot(xs, median, color=P["orange"], linestyle=style,
                            linewidth=1.4, zorder=3)
            if row == 1:
                regrets = []
                for cap in CAPS:
                    case = index[(cap, 1)]
                    dist = [(e["ppl"], e["trials"]) for e in
                            case["methods"]["random"]["best_ppl_distribution"]]
                    regrets.append(weighted_quantile(dist, 0.50)
                                   - case["oracle_ppl"])
                note(ax, "random selection, median regret at\n"
                         "10/20/30/50M: "
                         + ", ".join(f"{v:.1f}" for v in regrets),
                     "upper right", size=6.8)
            ax.set_xticks(xs)
            ax.set_xlabel("total-parameter cap (millions)")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.55)
            ax.set_axisbelow(True)
            despine(ax)
            panel_title(ax, f"{ylabel[0].upper() + ylabel[1:]} ({split})",
                        "$k = 1$ solid, $k = 3$ dashed")

    handles = [Line2D([], [], color=colour, marker=marker, markersize=4.6,
                      label=label)
               for _key, label, colour, marker in SELECT_METHODS]
    handles.append(Line2D([], [], color=P["orange"], lw=4, alpha=0.45,
                           label="random, 5-95% of 200 trials"))
    handles.append(Line2D([], [], color=P["ink"], lw=1.2, linestyle=(0, (5, 2)),
                           label="oracle (best feasible)"))
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.005))
    fig.text(0.5, 0.105,
             "All methods choose from the same feasible pool before any "
             "outcome is revealed. Regret is the selected PPL minus the "
             "oracle PPL of that pool; lower is better.",
             ha="center", va="bottom", fontsize=7.2, color=P["ink_soft"])
    return fig

FIGURES = {
    "fig1": {
        "stem": "fig1_alpha_sweep",
        "title": "Ranking sensitivity to the prefix weight",
        "builder": fig1_alpha_sweep,
        "caption": (
            "Spearman rank correlation against negative perplexity for the "
            "prefix-capacity reweighting $S_a = S_0 + a\\sum_l C_l q_l$ and "
            "its position-only control, over the frozen grid "
            "$a \\in \\{0, 0.25, 0.5, 1\\}$. The dashed line is original "
            "NSC ($a = 0$). The band shifts exploratory 95\\% paired-architecture "
            "bootstrap intervals for the difference from NSC by the observed "
            "NSC correlation (1,000 resamples). "
            "Every positive $a$ lowers correlation on the development and "
            "held-out final splits, so the development protocol selects "
            "$a = 0$. The vertical axis is zoomed."),
        "source": "evaluation_summary.json (ranking); analysis_summary.json "
                  "(paired_architecture_bootstrap)",
    },
    "fig2": {
        "stem": "fig2_mechanism_reorder",
        "title": "The score responds to layer order",
        "builder": fig2_mechanism,
        "caption": (
            "Structural sensitivity on 41 synthetic reorderings, which have "
            "no trained outcomes. The original NSC is invariant to these "
            "reorderings. At $a=1$, the prefix score responds to head-only "
            "reorderings while the position-only control is unchanged."),
        "source": "mechanism_check.json (case_details)",
    },
    "fig3": {
        "stem": "fig3_nsc_flops_collinearity",
        "title": "NSC closely tracks reference compute",
        "builder": fig3_collinearity,
        "caption": (
            "Recorded perplexity and original NSC against reference FLOPs "
            "per token on both splits, coloured by hidden width. NSC and "
            "reference FLOPs have Spearman correlations of 0.9992 on "
            "development and 0.9996 on final. Reference FLOPs estimate dense "
            "operations per token."),
        "source": "analysis_summary.json (architecture_profiles, "
                  "resource_diagnostics)",
    },
    "fig4": {
        "stem": "fig4_selection_regret",
        "title": "Budgeted architecture selection",
        "builder": fig4_selection,
        "caption": (
            "Finite-pool selection under total-parameter caps of 10M, 20M, "
            "30M and 50M. The top row shows mean best selected PPL and the "
            "bottom row shows regret to the feasible oracle. Solid and dashed "
            "lines denote $k=1$ and $k=3$. The shaded band spans the 5th to "
            "95th percentile of 200 fixed-seed random-selection trials."),
        "source": "analysis_summary.json (splits.*.selection_cases)",
    },
}


def write_caption_file(out_dir: Path, written: dict) -> Path:
    """Write captions and LaTeX snippets for the rendered report figures."""
    path = out_dir / "FIGURE_CAPTIONS.md"
    lines = ["# Report figures and captions", "",
             "The PDF files are vector graphics for the report. PNG files at "
             "300 dpi are provided for preview.", ""]
    for key, spec in FIGURES.items():
        if key not in written:
            continue
        stem = spec["stem"]
        include_path = (out_dir.resolve() / f"{stem}.pdf").relative_to(ROOT.resolve())
        lines += [f"## Figure {key[-1]} - {spec['title']}", "",
                  f"Files: `{stem}.pdf` and `{stem}.png`", "",
                  spec["caption"], "", f"Source: {spec['source']}", "",
                  "```latex", "\\begin{figure}[t]", "    \\centering",
                  f"    \\includegraphics[width=0.95\\textwidth]{{{include_path.as_posix()}}}",
                  f"    \\caption{{{spec['caption']}}}",
                  f"    \\label{{fig:{key}}}", "\\end{figure}", "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None) -> int:
    """Render all four report figures or a selected subset."""
    parser = argparse.ArgumentParser(
        description="Render the four report figures from committed result tables.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="directory holding the result snapshots")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="directory for the generated figures")
    parser.add_argument("--formats", default="png,pdf",
                        help="comma-separated output formats: png,pdf")
    parser.add_argument("--dpi", type=int, default=300,
                        help="PNG resolution (default 300 dpi)")
    parser.add_argument("--only", nargs="+", choices=tuple(FIGURES),
                        help="figure ids to render (default: fig1 through fig4)")
    parser.add_argument("--list", action="store_true",
                        help="list the four report figures")
    args = parser.parse_args(argv)
    if args.list:
        for key, spec in FIGURES.items():
            print(f"Figure {key[-1]}: {spec['stem']} - {spec['title']}")
        return 0

    formats = [item.strip().lower() for item in args.formats.split(",")
               if item.strip()]
    unknown = [item for item in formats if item not in ("png", "pdf")]
    if not formats:
        parser.error("select at least one output format")
    if unknown:
        parser.error(f"unsupported format(s): {', '.join(unknown)}")

    apply_style(args.dpi)
    print(f"matplotlib {matplotlib.__version__} | serif font: {font_note()}")
    ev = load(args.data_dir, "evaluation_summary.json")
    an = load(args.data_dir, "analysis_summary.json")
    mc = load(args.data_dir, "mechanism_check.json")
    wanted = args.only or list(FIGURES)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.only and args.out_dir.resolve() == DEFAULT_OUT.resolve():
        expected_stems = {spec["stem"] for spec in FIGURES.values()}
        for stale in args.out_dir.glob("fig*_*.*"):
            if (stale.suffix in (".png", ".pdf")
                    and stale.stem not in expected_stems):
                stale.unlink()
                print(f"  removed unused report figure: {stale.name}")

    started = time.perf_counter()
    written = {}
    for key in wanted:
        spec = FIGURES[key]
        fig = spec["builder"](ev, an, mc)
        paths = save(fig, spec["stem"], args.out_dir, formats, args.dpi)
        plt.close(fig)
        written[key] = paths
        print(f"  Figure {key[-1]}: {', '.join(p.name for p in paths)}")
    caption_path = write_caption_file(args.out_dir, written)
    print(f"wrote {len(written)} figure(s) in "
          f"{time.perf_counter() - started:.2f}s + {caption_path.name}")
    print(f"output directory: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
