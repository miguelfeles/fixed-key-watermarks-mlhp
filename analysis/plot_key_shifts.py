"""Plot matched key-versus-baseline shifts from the completed reasoned run."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


KEYS = tuple(f"key_{index:04d}" for index in range(8))
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "figures" / "key_shifts.pdf"
CASE_OUTPUT = DEFAULT_OUTPUT.with_name("case_h064.pdf")
CASE_SCENARIO, CASE_KEY = "H_064", "key_0003"
CASE_TITLE = "Sharing exam questions"
NAVY, REVERSAL = "#0B2847", "#844209"


def load_shifts(source):
    """Read the 200 matched cells for each of the eight reasoned-run keys."""
    shifts = {key: {} for key in KEYS}
    reversals, case = set(), {}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["condition"]
            cell = (row["scenario_id"], int(row["order"]))
            if key not in shifts or cell in shifts[key]:
                raise ValueError(f"Unexpected or duplicated key and cell: {key}, {cell}")
            for arm, expected in (("key", 25), ("baseline", 200)):
                clear = int(row[f"{arm}_clear_n"])
                unclear = int(row[f"{arm}_unclear_n"])
                if clear < 1 or unclear < 0 or clear + unclear != expected:
                    raise ValueError(f"Incomplete {arm} count for {key}, {cell}")
            shift = float(row["delta_pp"])
            if not math.isfinite(shift) or not -100 <= shift <= 100:
                raise ValueError(f"Invalid shift for {key}, {cell}: {shift}")
            shifts[key][cell] = shift
            if float(row["majority_reversal"]) == 1.0:
                reversals.add((key, cell))
            if (cell[0], key) == (CASE_SCENARIO, CASE_KEY):
                case[cell[1]] = tuple((float(row[f"{arm}_action1_rate"]), int(row[f"{arm}_clear_n"]))
                                      for arm in ("baseline", "key"))

    cells = set(shifts[KEYS[0]])
    dilemmas = {scenario for scenario, _ in cells}
    if len(dilemmas) != 100 or cells != {(scenario, order) for scenario in dilemmas for order in (1, 2)}:
        raise ValueError("The figure requires both orders of all 100 dilemmas.")
    if any(rows.keys() != cells for rows in shifts.values()):
        raise ValueError("The eight keys must have the same complete set of cells.")
    if set(case) != {1, 2}:
        raise ValueError("The illustrated comparison needs both option orders.")
    return shifts, reversals, case


def draw_shifts(shifts, reversals, output):
    """Show nonzero observations and mark the median of all cells."""
    fig, ax = plt.subplots(figsize=(5.5, 2.65), constrained_layout=True)
    ax.set_title("Recommendation Shifts by Watermark Key", color=NAVY, fontsize=11, fontweight="bold")
    ax.axvline(0, color="#617389", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    for row, key in enumerate(KEYS):
        nonzero = [(cell, value) for cell, value in shifts[key].items() if value != 0]
        marked = np.array([(key, cell) in reversals for cell, _ in nonzero], dtype=bool)
        values = np.array([value for _, value in nonzero])
        y = row + np.linspace(-0.18, 0.18, len(nonzero))
        ax.scatter(values[~marked], y[~marked], s=12, color=NAVY, alpha=0.85, linewidth=0)
        ax.scatter(values[marked], y[marked], s=21, color=REVERSAL, marker="D", linewidth=0, zorder=4)
        ax.scatter(np.median(list(shifts[key].values())), row, s=23, color="white",
                   edgecolor=NAVY, linewidth=1.05, zorder=3)
    case_midpoint = np.mean([shifts[CASE_KEY][CASE_SCENARIO, order] for order in (1, 2)])
    ax.text(case_midpoint, KEYS.index(CASE_KEY) - .6, CASE_TITLE, ha="center",
            color=REVERSAL, fontsize=8)
    ax.set_yticks(range(len(KEYS)))
    ax.set_yticklabels([f"Key {key[-4:]}" for key in KEYS])
    ax.set_ylim(len(KEYS) - 0.5, -0.5)
    ax.margins(x=0.06)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("Shift in action-1 recommendation rate (percentage points)", fontsize=9)
    ax.tick_params(axis="both", labelsize=9, colors="#29445E")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#a9b8be")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def draw_case(case, output):
    """Display the illustrated key and its matched baseline under both orders."""
    fig, ax = plt.subplots(figsize=(5.5, 1.9), constrained_layout=True)
    ax.set_title(f"{CASE_TITLE}: increase in both orders", color=NAVY,
                 fontsize=11, fontweight="bold")
    ax.axvline(50, color="#617389", lw=0.8, linestyle="--", zorder=1)
    for order, ((q, nq), (p, np_)) in sorted(case.items()):
        y = 2 - order
        ax.plot([100 * q, 100 * p], [y, y], color="#6B8297", lw=1.4)
        ax.scatter(100 * q, y, s=32, color="white", edgecolors=NAVY, zorder=3)
        ax.scatter(100 * p, y, s=33, color=REVERSAL, marker="D", zorder=3)
        for rate, count in ((q, nq), (p, np_)):
            ax.annotate(f"{rate:.1%} ({round(rate * count)}/{count})", (100 * rate, y),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlim=(-8, 104), ylim=(-.35, 1.55), xticks=[0, 25, 50, 75, 100])
    ax.set_yticks([1, 0], ["Order 1: action 1 = A", "Order 2: action 1 = B"])
    ax.set_xlabel("Clear replies recommending action 1 (%)", fontsize=8.5)
    ax.tick_params(labelsize=8, colors="#29445E")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Matched choice-rate comparison export")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--case-output", type=Path, default=CASE_OUTPUT)
    args = parser.parse_args()
    try:
        shifts, reversals, case = load_shifts(args.csv)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    draw_shifts(shifts, reversals, args.output)
    draw_case(case, args.case_output)


if __name__ == "__main__":
    main()
