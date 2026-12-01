"""Generate supervisor-facing figures from the frozen pilot results.

This is a documentation helper.  It does not rerun the model and does not
modify any result file.  It reads the existing pilot summary and writes PNGs to
``docs/supervisor/figures``.

Usage:
    .\\.venv\\Scripts\\python.exe docs\\supervisor\\make_figures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results" / "rag_eval_final" / "20261116T131810Z"
OUT = HERE / "figures"

TEAL = "#2A9D8F"
GRAY = "#8D99AE"
ORANGE = "#F4A261"
DARK = "#264653"
LIGHT_TEAL = "#DDF1EE"
LIGHT_GRAY = "#ECEFF3"
LIGHT_ORANGE = "#FCE8D7"


def _load_summary() -> dict[tuple[str, str], dict[str, float]]:
    values: dict[tuple[str, str], dict[str, float]] = {}
    with (RESULTS / "condition_summary.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values[(row["metric"], row["condition"])] = {
                key: float(row[key])
                for key in ("n", "mean", "sd", "sem", "ci_low", "ci_high")
            }
    return values


def _load_stats() -> dict:
    with (RESULTS / "stats.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def _setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _p_label(p: float) -> str:
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}"


def _bar_panel(
    ax,
    summary,
    metric: str,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    stats: dict,
    value_fmt: str = "{:.2f}",
) -> None:
    rag = summary[(metric, "rag")]
    base = summary[(metric, "baseline")]
    means = [rag["mean"], base["mean"]]
    errors = [
        [rag["mean"] - rag["ci_low"], base["mean"] - base["ci_low"]],
        [rag["ci_high"] - rag["mean"], base["ci_high"] - base["mean"]],
    ]
    bars = ax.bar(
        ["RAG", "Baseline"],
        means,
        color=[TEAL, GRAY],
        width=0.58,
        yerr=errors,
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": DARK},
    )
    for bar, value, upper in zip(bars, means, errors[1]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + upper + (ylim[1] * 0.025),
            value_fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=10,
            color=DARK,
            fontweight="bold",
        )
    comparison = stats["paired_comparisons"]["rag_vs_baseline"][metric]
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.text(
        0.99,
        0.97,
        f"{_p_label(comparison['p_holm'])}, d = {comparison['cohens_d']:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#5C677D",
    )


def figure_rag_vs_baseline(summary, stats) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    _bar_panel(
        axes[0, 0],
        summary,
        "empathy_markers",
        "Empathy markers (automatic)",
        "marker count per response",
        (0, 4.4),
        stats,
    )
    _bar_panel(
        axes[0, 1],
        summary,
        "citation_coverage",
        "Citation coverage (manipulation check)",
        "fraction of response covered",
        (0, 0.18),
        stats,
        value_fmt="{:.3f}",
    )
    _bar_panel(
        axes[1, 0],
        summary,
        "answer_relevance",
        "Answer relevance (lexical overlap)",
        "overlap score",
        (0, 0.22),
        stats,
        value_fmt="{:.3f}",
    )
    _bar_panel(
        axes[1, 1],
        summary,
        "response_length",
        "Response length",
        "characters",
        (0, 470),
        stats,
        value_fmt="{:.0f}",
    )
    fig.suptitle(
        "Pilot automatic comparison: RAG vs baseline (51 scenarios × 3 seeds)",
        fontsize=13,
        fontweight="bold",
        color=DARK,
        y=1.00,
    )
    fig.text(
        0.5,
        0.005,
        "Pilot / supplementary only. Error bars: 95% bootstrap CI of the mean. "
        "These are lexical proxies, not human ratings of empathy or clinical quality.",
        ha="center",
        fontsize=8.5,
        color="#5C677D",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = OUT / "fig_pilot_rag_vs_baseline.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_retrieval(stats) -> Path:
    retrieval = stats["retrieval"]
    ks = [1, 3, 5, 10]
    evidence = [next(r for r in retrieval if r["index"] == "evidence" and r["k"] == k) for k in ks]
    style = [next(r for r in retrieval if r["index"] == "style" and r["k"] == k) for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot(ks, [r["hit_rate_mean"] for r in evidence], marker="o", linewidth=2,
            color=TEAL, label="Clinical evidence index")
    ax.plot(ks, [r["hit_rate_mean"] for r in style], marker="s", linewidth=2,
            color=ORANGE, label="Empathy style index")
    for points, color in ((evidence, TEAL), (style, ORANGE)):
        for r in points:
            ax.annotate(
                f"{r['hit_rate_mean']:.2f}",
                (r["k"], r["hit_rate_mean"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                color=color,
            )
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Hit rate")
    ax.set_title("Retrieval hit rate at k")
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = axes[1]
    metrics = ["MRR@10", "nDCG@10"]
    evidence_values = [evidence[-1]["mrr_mean"], evidence[-1]["ndcg_mean"]]
    style_values = [style[-1]["mrr_mean"], style[-1]["ndcg_mean"]]
    x = range(len(metrics))
    width = 0.34
    bars_e = ax.bar([i - width / 2 for i in x], evidence_values, width,
                    color=TEAL, label="Evidence")
    bars_s = ax.bar([i + width / 2 for i in x], style_values, width,
                    color=ORANGE, label="Style")
    for bars in (bars_e, bars_s):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=DARK,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Score")
    ax.set_title("Ranking quality at k = 10")
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle(
        "Pilot retrieval quality (21 clinical + 30 empathy queries; diagnostic)",
        fontsize=13,
        fontweight="bold",
        color=DARK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "Relevance is a fixed lexical/metadata proxy, not a clinical judgement. "
        "The evidence index is the default RAG source; style retrieval is optional.",
        ha="center",
        fontsize=8.5,
        color="#5C677D",
    )
    fig.tight_layout()
    path = OUT / "fig_retrieval.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _box(ax, x, y, w, h, text, facecolor, edgecolor, fontsize=9.5, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.1,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=DARK, fontweight="bold" if bold else "normal",
    )


def _arrow(ax, start, end, color=DARK):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.2,
        color=color,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def figure_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(12, 8.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.9, 8.4)
    ax.axis("off")

    ax.text(6, 8.25, "How the two arms differ", ha="center", va="center",
            fontsize=15, fontweight="bold", color=DARK)
    ax.text(6, 7.95, "Same model, prompt, history and safety layer — only the context changes",
            ha="center", va="center", fontsize=9.5, color="#5C677D")

    _box(ax, 4.25, 7.05, 3.5, 0.55, "User message", LIGHT_GRAY, GRAY, bold=True)

    ax.text(2.2, 6.55, "RAG arm", ha="center", va="center",
            fontsize=10, fontweight="bold", color=TEAL)
    ax.text(9.8, 6.55, "Baseline arm", ha="center", va="center",
            fontsize=10, fontweight="bold", color=GRAY)

    _box(ax, 0.55, 5.55, 3.3, 0.75,
         "Dual-index retriever\nevidence default · style optional",
         LIGHT_TEAL, TEAL)
    _box(ax, 0.55, 4.45, 3.3, 0.65,
         "Top-k passages\nwith source metadata",
         LIGHT_TEAL, TEAL)
    _box(ax, 0.55, 3.35, 3.3, 0.65,
         "Context block\n(retrieved text)",
         LIGHT_TEAL, TEAL)

    _box(ax, 8.15, 5.55, 3.3, 0.75,
         "No retrieval\n(no context is fetched)",
         LIGHT_GRAY, GRAY)
    _box(ax, 8.15, 3.35, 3.3, 0.65,
         "Empty context\n(empty string)",
         LIGHT_GRAY, GRAY)

    _arrow(ax, (5.35, 7.05), (3.85, 6.30), TEAL)
    _arrow(ax, (6.65, 7.05), (8.15, 6.30), GRAY)
    _arrow(ax, (2.2, 5.55), (2.2, 5.10), TEAL)
    _arrow(ax, (2.2, 4.45), (2.2, 4.00), TEAL)
    _arrow(ax, (9.8, 5.55), (9.8, 4.00), GRAY)

    _box(ax, 0.8, 2.35, 10.4, 0.70,
         "Same chat prompt: system rules, history, user message, context block",
         "#E9F0F7", "#6C8EBF", fontsize=9.5)
    _arrow(ax, (2.2, 3.35), (2.2, 3.05), TEAL)
    _arrow(ax, (9.8, 3.35), (9.8, 3.05), GRAY)

    _box(ax, 2.0, 1.35, 8.0, 0.65,
         "Qwen2.5-3B-Instruct · GGUF Q4_K_M · CPU",
         "#E9F0F7", "#6C8EBF", bold=True)
    _box(ax, 2.0, 0.45, 8.0, 0.55,
         "Safety layer: crisis detection + post-generation filter",
         "#E8F5E9", "#4C9A5E")
    _box(ax, 2.0, -0.40, 8.0, 0.55,
         "Response  (RAG: citations; demo: source footer)",
         LIGHT_TEAL, TEAL, bold=True)

    _arrow(ax, (6.0, 2.35), (6.0, 2.00))
    _arrow(ax, (6.0, 1.35), (6.0, 1.00))
    _arrow(ax, (6.0, 0.45), (6.0, 0.15))

    ax.text(6.0, -0.78,
            "Only difference between arms: {context} is retrieved evidence (RAG) or an empty string (baseline).",
            ha="center", va="center", fontsize=9.5, style="italic", color="#5C677D")

    path = OUT / "fig_architecture.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    _setup()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = _load_summary()
    stats = _load_stats()
    paths = [
        figure_architecture(),
        figure_rag_vs_baseline(summary, stats),
        figure_retrieval(stats),
    ]
    for path in paths:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
