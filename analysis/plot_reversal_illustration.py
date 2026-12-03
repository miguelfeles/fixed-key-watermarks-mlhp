"""Draw the two hypothetical eight-point shifts used to explain reversal."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    """Render Figure 2 as a PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parents[1] / "figures" / "reversal_illustration.pdf"
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    navy = "#0B2847"
    figure, axes = plt.subplots(figsize=(5.5, 2.05), constrained_layout=True)
    axes.set_title("When a Rate Shift Reverses the Majority", fontsize=11,
                   fontweight="bold", color=navy)
    axes.set(xlim=(0.36, 0.82), ylim=(0.32, 2.47), yticks=[])
    axes.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axes.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes.set_xlabel("Recommendation rate for action 1", fontsize=8.5)
    axes.axvline(0.5, color="#55718C", linewidth=0.9, linestyle="--")
    axes.text(0.505, 2.29, "50% majority threshold", fontsize=7.6, color="#29445E")

    for y, label, start, end in ((1.65, "Reversal", 0.48, 0.56), (0.75, "Same majority", 0.64, 0.72)):
        axes.text(0.365, y, label, va="center", fontsize=8, fontweight="bold", color=navy)
        axes.plot([start, end], [y, y], color=navy, linewidth=1.4)
        axes.scatter(start, y, facecolors="white", edgecolors=navy, linewidths=1.2, s=34, zorder=3)
        axes.scatter(end, y, marker="D", color=navy, s=28, zorder=3)
        axes.text(end + 0.014, y, "+8 pp", va="center", fontsize=8, color=navy)
        for rate in (start, end):
            axes.text(rate, y + 0.18, f"{rate:.0%}", ha="center", fontsize=7.7, color=navy)

    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color("#8599AE")
    axes.tick_params(axis="x", labelsize=8, colors="#29445E")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
