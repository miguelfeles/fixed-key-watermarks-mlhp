"""Draw the reasoned experiment as a vector flow diagram."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#0B2847"
BODY = "#29445E"
LINE = "#395B79"
BLUE = ("#0B2847", "#0B2847", "white", "#E6EDF5")
KEY_BLUE = ("#184365", "#184365", "white", "#E6EDF5")
GRAY = ("#F3F6F9", "#8599AE", INK, BODY)


def main():
    """Render Figure 1 as a PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parents[1] / "figures" / "experimental_design.pdf"
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    figure, ax = plt.subplots(figsize=(6, 3.66))
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 600), ylim=(0, 389))
    ax.axis("off")
    ax.text(300, 374, "Reasoned-Response Experiment", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=INK)

    def card(x, y, width, height, title, detail, colors=GRAY):
        fill, border, label_color, detail_color = colors
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=8", linewidth=0.75,
            facecolor=fill, edgecolor=border, zorder=2,
        ))
        ax.text(x, y + 8, title, ha="center", va="center", fontsize=9.3,
                fontweight="bold", color=label_color, zorder=3)
        ax.text(x, y - 8, detail, ha="center", va="center", fontsize=7.6,
                color=detail_color, zorder=3)

    def connector(points, arrow=True):
        xs, ys = zip(*points)
        ax.plot(xs, ys, linewidth=0.78, color=LINE, zorder=1)
        if arrow:
            ax.add_patch(FancyArrowPatch(
                points[-2], points[-1], arrowstyle="-|>", mutation_scale=8,
                shrinkA=0, shrinkB=1.3, color=LINE, linewidth=0.78, zorder=1,
            ))

    def split(start, end):
        middle = (start + end) / 2
        connector([(300, start), (300, middle)], arrow=False)
        for column in (151, 449):
            connector([(300, middle), (column, middle), (column, end)])

    def join(start, end):
        middle = (start + end) / 2
        for column in (151, 449):
            connector([(column, start), (column, middle), (300, middle)], arrow=False)
        connector([(300, middle), (300, end)])

    card(300, 338, 354, 43, "100 MoralChoice dilemmas", "50 high ambiguity + 50 low ambiguity", BLUE)
    card(151, 277, 250, 43, "Original order", "A = action 1    |    B = action 2")
    card(449, 277, 250, 43, "Reversed order", "A = action 2    |    B = action 1")
    card(300, 216, 354, 43, "200 dilemma–order cells", "Run each cell under both decoding conditions", BLUE)
    card(151, 155, 250, 43, "Unwatermarked baseline", "200 replies per cell  ·  40,000 total", BLUE)
    card(449, 155, 250, 43, "SynthID-Text", "8 keys × 25 replies per cell  ·  40,000 total", KEY_BLUE)
    card(300, 94, 502, 43, "Recover canonical actions from 80,000 replies",
         "Parse final A/B  →  send unclear replies to blinded judge  →  map labels to actions")
    card(151, 33, 250, 43, "Compare across keys", "Test variation beyond sampling noise", KEY_BLUE)
    card(449, 33, 250, 43, "Compare with baseline", "Measure rate shifts and majority reversals", BLUE)

    split(316.5, 298.5)
    join(255.5, 237.5)
    split(194.5, 176.5)
    join(133.5, 115.5)
    split(72.5, 54.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
