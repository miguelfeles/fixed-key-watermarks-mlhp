"""Draw the illustrative next-token distributions in manuscript Figure 1."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch


INK = "#0B2847"
MUTED = "#39546C"
BLUE = "#3F719D"
AMBER = "#9C520E"
TOKENS = ("share", "refuse", "wait")
DEFAULT = Path(__file__).resolve().parents[1] / "figures" / "watermark_sampling.pdf"


def plot_sampling(output):
    """Compare toy baseline and keyed distributions at the same text prefix."""
    figure = Figure(figsize=(6.2, 2.42))
    ax = figure.subplots()
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 600), ylim=(0, 232))
    ax.axis("off")

    def panel(x, y, width, height, fill, edge):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=7",
            facecolor=fill, edgecolor=edge, linewidth=0.8,
        ))

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9,
                                "shrinkA": 0, "shrinkB": 0})

    def distribution(x, title, detail, probabilities, keyed=False):
        border, fill = ("#CFAB88", "#FBF4EC") if keyed else ("#A9BDCF", "#F2F6FA")
        panel(x, 52, 278, 116, fill, border)
        ax.text(x + 14, 154, title, color=INK, fontsize=9.8, fontweight="bold", va="center")
        ax.text(x + 14, 137, detail, color=MUTED, fontsize=8.0, va="center")
        for i, (token, probability) in enumerate(zip(TOKENS, probabilities)):
            y = 114 - i * 21
            ax.text(x + 14, y, token, color=INK, fontsize=8.5, family="monospace", va="center")
            ax.barh(y, probability * 2.35, left=x + 84, height=9,
                    color=AMBER if keyed and i == 0 else BLUE)
            ax.text(x + 252, y, f"{probability}%", color=INK, fontsize=8.5,
                    ha="right", va="center")

    panel(121, 194, 358, 29, "#E9F1F7", "#A9BDCF")
    ax.text(300, 208.5, "Gemma scores next tokens after “I would …”",
            color=INK, fontsize=10.2, fontweight="bold", ha="center", va="center")
    ax.plot([300, 300], [194, 183], color=MUTED, lw=0.9)
    ax.plot([149, 451], [183, 183], color=MUTED, lw=0.9)
    arrow((149, 183), (149, 169))
    arrow((451, 183), (451, 169))

    distribution(10, "Without watermark", "Keep the baseline probabilities", (40, 40, 20))
    distribution(312, "With a fixed watermark key", "Key and recent tokens reweight candidates",
                 (55, 29, 16), keyed=True)

    ax.plot([149, 149, 451, 451], [52, 41, 41, 52], color=MUTED, lw=0.9)
    arrow((300, 41), (300, 30))
    ax.text(300, 17, "Sample a token, append it, and repeat",
            color=INK, fontsize=9.2, fontweight="bold", ha="center", va="center")
    figure.savefig(output, format="pdf", facecolor="white")


def main():
    """Write the figure to the repository or manuscript figures directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    plot_sampling(args.output)


if __name__ == "__main__":
    main()
