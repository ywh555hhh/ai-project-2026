#!/usr/bin/env python3
"""Generate the three report tables from committed experiment snapshots.

All values come from ``experiments/data/``. The script reads no labels and
performs no parameter selection or evaluation. It writes Markdown, LaTeX and
CSV outputs for the ranking, benchmark-panel and budgeted-selection tables.

Run from the repository root::

    python experiments/make_tables.py
    python experiments/make_tables.py --only table1 table3
    python experiments/make_tables.py --out-dir build/tables

Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
DEFAULT_OUT = ROOT / "tables"
SPLITS = ("development", "final")
SPLIT_SHORT = {"development": "dev", "final": "final"}
TEXT_WIDTH_PT = 16.0 / 2.54 * 72.0  # A4 with 2.5 cm margins
TABCOLSEP_PT = 4.0
TABLE_IDS = ("table1", "table2", "table3")


def f4(value) -> str:
    """Format a value to four decimal places, or show n/a if missing."""
    return "n/a" if value is None else f"{float(value):.4f}"


def f3(value) -> str:
    """Format a value to three decimal places, or show n/a if missing."""
    return "n/a" if value is None else f"{float(value):.3f}"


def f6(value) -> str:
    """Format a value to six decimal places, or show n/a if missing."""
    return "n/a" if value is None else f"{float(value):.6f}"


def integer(value) -> str:
    """Display an integer count or a dash when no count is available."""
    return "-" if value is None else f"{int(value):d}"


def latex_escape(text: str) -> str:
    """Escape a plain string for LaTeX.  Math already in $...$ is kept."""
    out = []
    in_math = False
    for char in text:
        if char == "$":
            in_math = not in_math
            out.append(char)
            continue
        if in_math:
            out.append(char)
            continue
        out.append({"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}",
                    "\\": r"\textbackslash{}", "|": r"\textbar{}"}.get(char, char))
    return "".join(out)


def estimate_width_pt(header, rows, font_pt: float = 10.0) -> float:
    """Conservative estimate of the natural width of a table.

    Used only to decide whether the LaTeX output has to be scaled down to
    the text width; it is never used to change a reported value.
    """
    def text_width(text: str) -> float:
        """Approximate glyph widths in text and inline LaTeX math."""
        width = 0.0
        in_math = False
        for chunk in text.split("$"):
            if in_math:
                # A LaTeX command is one glyph, not one glyph per character.
                for part in re.split(r"(\\[a-zA-Z]+)", chunk):
                    if not part:
                        continue
                    if part.startswith("\\"):
                        width += 0.60 * font_pt
                    elif part.isdigit():
                        width += 0.50 * font_pt
                    elif part.isalpha():
                        width += 0.52 * font_pt
                    else:
                        width += 0.38 * font_pt
            else:
                for char in chunk:
                    if char == " ":
                        width += 0.25 * font_pt
                    elif char.isdigit():
                        width += 0.50 * font_pt
                    elif char.isupper():
                        width += 0.62 * font_pt
                    elif char.isalpha():
                        width += 0.47 * font_pt
                    else:
                        width += 0.34 * font_pt
            in_math = not in_math
        return width

    columns = [text_width(str(h)) for h in header]
    for row in rows:
        for index, cell in enumerate(row):
            if index < len(columns):
                columns[index] = max(columns[index], text_width(str(cell)))
    return sum(columns) + 2 * TABCOLSEP_PT * len(columns)


def load(data_dir: Path, name: str) -> dict:
    """Load a report input from the selected experiment data directory."""
    with (data_dir / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def render_markdown(table: dict) -> str:
    """Render the table, caption and notes as GitHub-compatible Markdown."""
    header = table["header"]
    rule = ["---"] * len(header)
    lines = [f"**{table['title']}**", "", table["caption"], ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(rule) + "|")
    for row in table["rows"]:
        lines.append("| " + " | ".join(cell.replace("|", "\\|")
                                       for cell in row) + " |")
    lines.append("")
    for note in table.get("notes", []):
        lines.append(f"- {note}")
    if table.get("notes"):
        lines.append("")
    return "\n".join(lines)


def render_latex(table: dict) -> str:
    """Render a booktabs table, scaling down only if it exceeds the text width."""
    header = table["header"]
    align = table["align"]
    spec = align
    natural = estimate_width_pt(header, table["rows"])
    scale = TEXT_WIDTH_PT / natural if natural else 1.0
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{{latex_escape(table['caption'])}}}",
             f"\\label{{tab:{table['id']}}}",
             f"\\setlength{{\\tabcolsep}}{{{TABCOLSEP_PT:g}pt}}"]
    if scale < 1.0:
        # The table is wider than the text block: scale it to fit exactly.
        lines.append("\\resizebox{\\textwidth}{!}{%")
    lines += [f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
              " & ".join(latex_escape(h) for h in header) + r" \\",
              "\\midrule"]
    for row in table["rows"]:
        lines.append(" & ".join(latex_escape(str(c)) for c in row) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if scale < 1.0:
        lines.append("}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def render_csv(table: dict) -> str:
    """Serialize the header and rows as CSV without captions or notes."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(table["header"])
    for row in table["rows"]:
        writer.writerow(row)
    return buffer.getvalue()


def table1_ranking(evaluation: dict) -> dict:
    """Compact core-method ranking table for the four-to-six-page report."""
    rows = []
    core_methods = (
        "original_nsc", "position_example", "sensitivity_a1.0",
        "position_control_a1.0", "reported_parameters", "reference_flops",
    )
    labels = {
        "original_nsc": "NSC / selected score ($\\alpha=0$)",
        "position_example": "position example",
        "sensitivity_a1.0": "prefix ($\\alpha=1$)",
        "position_control_a1.0": "position control ($\\alpha=1$)",
        "reported_parameters": "reported parameters",
        "reference_flops": "reference FLOPs",
    }
    for key in core_methods:
        dev = evaluation["ranking"]["development"][key]
        fin = evaluation["ranking"]["final"][key]
        rows.append([
            labels[key],
            f6(dev["spearman_rho"]),
            f6(dev["all_pairs"]["tau_b"]),
            f6(dev["size_controlled_pairs"]["tau_b"]),
            f6(fin["spearman_rho"]),
            f6(fin["all_pairs"]["tau_b"]),
            f6(fin["size_controlled_pairs"]["tau_b"]),
        ])
    return {
        "id": "table1",
        "stem": "table1_ranking_baselines",
        "title": "Core ranking methods and baselines",
        "caption": (
            "Spearman $\\rho$ and Kendall $\\tau_b$ against negative "
            "perplexity over all pairs, plus the size-controlled restricted "
            "$\\tau_b$ (same hidden width, total-parameter ratio "
            "$\\min/\\max \\geq 0.90$), on both splits. The selected score "
            "is original NSC because development selection chose "
            "$\\alpha=0$. The positive-weight rows compare the prefix and "
            "position-only scores at $\\alpha=1$. Reference FLOPs has one "
            "development score-tied pair. Both splits have distinct outcomes."),
        "header": ["Method", "dev $\\rho$", "dev $\\tau_b$",
                   "dev restr. $\\tau_b$", "final $\\rho$", "final $\\tau_b$",
                   "final restr. $\\tau_b$"],
        "align": "lrrrrrr",
        "rows": rows,
        "notes": [
            "Figure 1 shows all tested weights. At the frozen $\\alpha=0$, "
            "the student score, ablation and position-only control coincide "
            "with original NSC.",
            "Table 2 gives the counts of overlapping restricted pairs.",
        ],
    }


def table3_budget_selection(analysis: dict) -> dict:
    """Combine selected PPL and regret in the compact report selection table."""
    rows = []
    method_keys = ("original_nsc", "position_example",
                   "reported_parameters", "reference_flops", "random")
    for split in SPLITS:
        for case in analysis["splits"][split]["selection_cases"]:
            methods = case["methods"]
            values = [f"{f3(methods[key]['mean_best_ppl'])}/"
                      f"{f3(methods[key]['mean_regret'])}" for key in method_keys]
            values[-1] += f" ({f3(methods['random']['sd_best_ppl'])})"
            rows.append([
                SPLIT_SHORT[split],
                f"{case['parameter_cap'] // 1000000}/{case['k']}",
                *values,
            ])
    return {
        "id": "table3",
        "stem": "table3_budget_selection",
        "title": "Budgeted architecture selection on both splits",
        "caption": (
            "For each split and total-parameter cap / shortlist-size pair "
            "($k$), each method cell reports mean best selected PPL / "
            "regret to the feasible-pool oracle. "
            "The random cell adds the standard deviation of selected PPL "
            "over 200 fixed-seed trials in parentheses. Scorer ties use "
            "the same trial count. The frozen score is original NSC "
            "($\\alpha=0$)."),
        "header": ["Split", "Cap M / $k$", "NSC", "Pos.", "Params",
                   "FLOPs", "Random"],
        "align": "lrrrrrr",
        "rows": rows,
    }


def table2_benchmark_panel(manifest: dict) -> dict:
    """Summarize the archived panel and its disjoint development/final splits."""
    rows = []
    outcomes = {"valid_ppl": "Validation PPL", "test_ppl": "Test PPL"}
    for split in SPLITS:
        entry = manifest["splits"][split]
        pools = entry["parameter_cap_eligible"]
        caps = sorted(pools, key=lambda cap: int(cap.rstrip("M")))
        pool_counts = "/".join(str(pools[cap]) for cap in caps)
        rows.append([
            split,
            integer(entry["count"]),
            integer(entry["size_controlled_pairs"]),
            pool_counts,
            outcomes[entry["label_field"]],
        ])
    return {
        "id": "table2",
        "stem": "table2_benchmark_panel",
        "title": "Benchmark panel and split summary",
        "caption": (
            "The archived GPT-2 / Transformer-XL-style panel contains 200 "
            "architectures, split into disjoint development and final "
            "architecture sets. Restricted pairs use the same-width and "
            "total-parameter ratio rule $\\min/\\max \\geq 0.90$. Pool counts "
            "are listed for the 10M/20M/30M/50M total-parameter caps. "
            "The final split holds out architectures within the same archive."),
        "header": ["Split", "Architectures", "Restricted pairs", "Pools", "Outcome"],
        "align": "lrrrl",
        "rows": rows,
        "notes": [
            "Each architecture has one recorded outcome. Training seeds, "
            "tokens and hardware metadata are unavailable.",
        ],
    }


def write_index(out_dir: Path, tables: list) -> Path:
    """Write the report table index with captions and LaTeX snippets."""
    path = out_dir / "TABLES.md"
    lines = [
        "# Report tables and captions", "",
        "Generated from the committed result snapshots in `experiments/data/`. "
        "Full protocol, results and supplementary diagnostics are in "
        "[EVALUATION.md](../EVALUATION.md).", "",
    ]
    for table in tables:
        lines += [f"## Table {table['id'][-1]} - {table['title']}", "",
                  table["caption"], "",
                  render_markdown(table).split("\n", 3)[3].strip(), "",
                  "```latex", render_latex(table).rstrip(), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None) -> int:
    """Render all three report tables or a selected subset."""
    parser = argparse.ArgumentParser(
        description="Generate the three report tables from committed snapshots.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="directory holding the result snapshots")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="directory for the generated tables")
    parser.add_argument("--formats", default="md,tex,csv",
                        help="comma-separated output formats: md,tex,csv")
    parser.add_argument("--only", nargs="+", choices=TABLE_IDS,
                        help="table ids to render (default: table1 through table3)")
    parser.add_argument("--list", action="store_true",
                        help="list the three report tables")
    args = parser.parse_args(argv)
    if args.list:
        print("Table 1: ranking baselines")
        print("Table 2: benchmark panel")
        print("Table 3: budgeted selection")
        return 0

    formats = [item.strip().lower() for item in args.formats.split(",")
               if item.strip()]
    unknown = [item for item in formats if item not in ("md", "tex", "csv")]
    if not formats:
        parser.error("select at least one output format")
    if unknown:
        parser.error(f"unsupported format(s): {', '.join(unknown)}")

    sources = {
        "table1": (table1_ranking, "evaluation_summary.json"),
        "table2": (table2_benchmark_panel, "benchmark_manifest.json"),
        "table3": (table3_budget_selection, "analysis_summary.json"),
    }
    wanted = set(args.only or TABLE_IDS)
    tables = [builder(load(args.data_dir, name))
              for table_id, (builder, name) in sources.items() if table_id in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    renderers = {"md": render_markdown, "tex": render_latex, "csv": render_csv}
    started = time.perf_counter()
    expected_stems = {table["stem"] for table in tables}
    if not args.only and args.out_dir.resolve() == DEFAULT_OUT.resolve():
        for stale in args.out_dir.glob("table*_*.*"):
            if (stale.suffix in (".md", ".tex", ".csv")
                    and stale.stem not in expected_stems):
                stale.unlink()
                print(f"  removed unused report table: {stale.name}")

    for table in tables:
        if any(len(row) != len(table["header"]) for row in table["rows"]):
            raise SystemExit(f"{table['stem']}: row width does not match header")
        for fmt in formats:
            path = args.out_dir / f"{table['stem']}.{fmt}"
            path.write_text(renderers[fmt](table), encoding="utf-8")
        print(f"Table {table['id'][-1]}: {table['stem']} ({len(table['rows'])} rows)")

    write_index(args.out_dir, tables)
    print(f"wrote {len(tables)} table(s) in {time.perf_counter() - started:.2f}s")
    print(f"output directory: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
