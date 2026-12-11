"""The figure for the paper (report/main.tex), sized for the LNCS text width (12.2 cm).

Reads the result CSVs that `main` wrote to results/ and writes report/figures/. Run `main` first.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("report/figures")
TEXT_WIDTH = 12.2 / 2.54  # LNCS text width in inches
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

METHODS = {  # label -> (runs file, color)
    "MSMP": ("runs_msmp.csv", "#008a17"),
    "MSMP+": ("runs_msmp_plus.csv", "#6a4ce2"),
    "Ours": ("runs_title.csv", "#e87ba4"),
}
PANELS = {
    "pair_completeness": "Pair completeness",
    "pair_quality": "Pair quality",
    "f1_star": "F1*",
    "f1": "F1",
}
# Published values (fraction of comparisons, value), drawn as hollow markers. MSMP reports the
# fraction relative to the comparisons of MSM, so these x positions are approximate.
PUBLISHED = {
    "MSMP": {
        "pair_completeness": [(0.001, 0.44), (0.03, 0.533), (0.183, 0.80), (0.744, 0.955)],
        "pair_quality": [(0.001, 0.25)],
        "f1": [(0.05, 0.477)],
    },
    "MSMP+": {"pair_completeness": [(0.10, 0.80)], "f1": [(0.05, 0.49)]},
}
MSM_F1 = 0.525  # MSM without LSH, on this dataset (reported by MSMP)


def _serif_font() -> str:
    """Latin Modern (the LaTeX font) if it is installed, else matplotlib's own serif font."""
    for path in font_manager.findSystemFonts(fontext="ttf"):  # also lists .otf files
        if Path(path).name in {"lmroman10-regular.otf", "lmroman10-bold.otf"}:
            font_manager.fontManager.addfont(path)
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Latin Modern Roman" if "Latin Modern Roman" in names else "DejaVu Serif"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": _serif_font(),
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )


def _mean(runs: pd.DataFrame) -> pd.DataFrame:
    """Average over bootstraps per LSH setting; the no-LSH row (bands NaN) is kept."""
    mean = runs.groupby(["bands", "rows"], dropna=False).mean(numeric_only=True).reset_index()
    return mean.sort_values("fraction_of_comparisons")


def comparison_figure() -> None:
    """PC, PQ, F1* and F1 against the fraction of comparisons for MSMP, MSMP+ and ours."""
    means = {label: _mean(pd.read_csv(RESULTS_DIR / f)) for label, (f, _) in METHODS.items()}
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 0.62 * TEXT_WIDTH), sharex=True)
    for ax, (metric, title) in zip(axes.flat, PANELS.items(), strict=True):
        for label, mean in means.items():
            color = METHODS[label][1]
            lsh, all_pairs = mean[mean.bands.notna()], mean[mean.bands.isna()]
            ax.plot(
                lsh.fraction_of_comparisons, lsh[metric], color=color, linewidth=1.3,
                marker="o", markersize=2.2, label=label,
            )  # fmt: skip
            # Comparing all pairs is not an LSH setting: a separate point, not on the line.
            ax.plot(all_pairs.fraction_of_comparisons, all_pairs[metric], color=color,
                    marker="o", markersize=3, linestyle="none")  # fmt: skip
            for x, y in PUBLISHED.get(label, {}).get(metric, []):
                ax.plot(x, y, marker="D", markersize=4, markerfacecolor="white",
                        markeredgecolor=color, markeredgewidth=1.1, linestyle="none")  # fmt: skip
        if metric == "f1":
            ax.plot(1.0, MSM_F1, marker="s", markersize=4, markerfacecolor="white",
                    markeredgecolor=INK, markeredgewidth=1.0, linestyle="none")  # fmt: skip
            ax.annotate("MSM", (1.0, MSM_F1), xytext=(-4, -9), textcoords="offset points",
                        ha="right", fontsize=6.5, color=INK)  # fmt: skip
        ax.set_title(title, loc="left", pad=3)
        ax.set_xscale("log")
        ax.set_xlim(5e-5, 1.3)
        ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}%"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(bottom=0)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Fraction of comparisons (log scale)")
    handles = [line for line in axes[0, 0].get_lines() if line.get_label() in METHODS]
    labels = [str(line.get_label()) for line in handles]
    published = Line2D([], [], marker="D", markersize=4, markerfacecolor="white",
                           markeredgecolor=MUTED, linestyle="none")  # fmt: skip
    fig.legend(
        [*handles, published], [*labels, "published value"], loc="upper center", ncol=4,
        frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=1.0)
    fig.savefig(FIGURES_DIR / "comparison.pdf")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    comparison_figure()
    print(f"written to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
