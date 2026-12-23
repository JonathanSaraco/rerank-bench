"""Latency vs. quality chart for the README, one panel per run folder.

Usage:
    uv run python scripts/plot_latency.py \
        --run "SciFact=results/scifact_full" --run "FiQA=results/fiqa_full_minilm"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

COLORS = {"bm25": "#257de0", "dense": "#f47230", "hybrid (RRF)": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def ms_label(x: float, _pos=None) -> str:
    return f"{x / 1000:g} s" if x >= 1000 else f"{x:g} ms"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, metavar="TITLE=DIR",
                   help="panel title and folder containing results.csv (repeatable)")
    p.add_argument("--out", default="docs/latency_vs_quality.png")
    args = p.parse_args()
    runs = [r.split("=", 1) for r in args.run]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    # Shared y-axis, so the same vertical distance means the same nDCG change in every panel.
    fig, axes = plt.subplots(
        1, len(runs), figsize=(4.8 * len(runs), 4.4), squeeze=False, sharey=True)
    for ax, (title, folder) in zip(axes[0], runs):
        df = pd.read_csv(Path(folder) / "results.csv").set_index("config")
        df["ms"] = df["first_stage_ms"] + df["rerank_ms"]
        for base, color in COLORS.items():
            a, b = df.loc[base], df.loc[f"{base} + rerank"]
            ax.plot([a.ms, b.ms], [a["ndcg@10"], b["ndcg@10"]], color=color, lw=2, zorder=2)
            ax.scatter(a.ms, a["ndcg@10"], s=70, facecolor="white", edgecolor=color,
                       linewidth=2, zorder=3)
            ax.scatter(b.ms, b["ndcg@10"], s=80, facecolor=color, edgecolor="white",
                       linewidth=2, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(2, 3000)
        ax.set_xticks([10, 100, 1000])
        ax.xaxis.set_major_formatter(ms_label)
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Latency per query (log scale)", color=MUTED)
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        ax.margins(y=0.12)
    axes[0][0].set_ylabel("nDCG@10", color=MUTED)

    handles = [Line2D([], [], color=c, lw=2, label=n) for n, c in COLORS.items()]
    handles += [
        Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=MUTED, mew=2,
               label="first stage only"),
        Line2D([], [], ls="", marker="o", ms=9, color=MUTED, label="+ rerank"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
