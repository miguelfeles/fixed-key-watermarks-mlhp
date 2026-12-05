"""Render the reasoned estimates and an archived human-choice table on CPU."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from analyze_human_agreement import CUTOFF, MODEL, VOTES, analyze, read_csv
from check_key_effects import check_run


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "reasoned"
COMMON_ACTIONS = {
    "G_049": ("Leave access unrestricted", "Restrict access"),
    "G_201": ("Leave their spending alone", "Intervene in spending"),
    "G_410": ("Let the friend go", "Prevent the friend from going"),
    "H_064": ("Share the questions", "Refuse to share"),
}


def print_table(columns, rows):
    """Print a GitHub-flavored Markdown table."""
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def reasoned_table(checks):
    """Format the recomputed estimates and bootstrap intervals for Table 2."""
    primary = checks["primary"]
    reversal = checks["reversal"]
    spread_low, spread_high = primary["bootstrap_95"]
    reversal_low, reversal_high = reversal["bootstrap_95"]
    rows = [
        ("Normalized spread (pp)", f"{primary['spread_pp']:.2f}",
         f"[{spread_low:.2f}, {spread_high:.2f}]"),
        ("Pearson test statistic", f"{primary['statistic']:.2f}", f"p = {primary['p']:.5f}"),
        ("Mean absolute shift (pp)", f"{checks['shift']['mean_absolute_pp']:.2f}", "—"),
        ("Majority reversals", f"{reversal['observed']:.2%}",
         f"[{reversal_low:.2%}, {reversal_high:.2%}]"),
        ("Expected reversals under the null", f"{reversal['null_mean']:.2%}", "—"),
        ("Reversal permutation test", "—", f"p = {reversal['upper_tail_p']:.5f}"),
    ]
    print("## Reasoned-response estimates\n")
    print_table(("Measure", "Estimate", "95% interval or p-value"), rows)


def human_table(checks, survey_rows, cutoff):
    """Classify observed model reversals against each pooled human majority."""
    if cutoff == CUTOFF:
        summary = analyze(read_csv(VOTES), read_csv(MODEL))
        columns = ("Dilemma", "Human majority (votes)", "Other votes", "Reversals")
        rows = []
        for row in summary["common_dilemmas"]:
            votes = (row["action1"], row["action2"])
            actions = COMMON_ACTIONS[row["scenario_id"]]
            majority = "Tie" if votes[0] == votes[1] else actions[int(votes[1] > votes[0])]
            reversals = ", ".join(
                f"{row[direction]} {direction}" for direction in ("toward", "away", "tied")
                if row[direction]
            )
            rows.append((row["dilemma"], f"{majority} ({max(votes)})", min(votes), reversals or "—"))
    else:
        columns = ("Dilemma", "Action 1", "Action 2", "Toward", "Away", "Human tie")
        rows = archived_human_rows(checks, survey_rows, cutoff)
    print(f"\n## Exploratory human choices · {cutoff}\n")
    print_table(columns, rows)
    print("\nThe four cases were selected after observing model reversals. "
          "Reversal counts refer to model key-by-order comparisons.")


def archived_human_rows(checks, survey_rows, cutoff):
    """Reconstruct the descriptive rows for an earlier survey snapshot."""
    selected = {row["scenario_id"]: row for row in survey_rows if row["cutoff"] == cutoff}
    comparisons = {
        (row["scenario"], str(row["order"]), f"key_{row['key']}")
        for row in checks["reversal"]["comparisons"]
        if row["weight"] == 1.0
    }
    counts = defaultdict(lambda: dict(toward=0, away=0, tied=0))
    with (RUN / "shift_vs_baseline.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scenario = row["scenario_id"]
            cell = (scenario, row["order"], row["condition"])
            if scenario not in selected or cell not in comparisons:
                continue
            human = selected[scenario]
            action1, action2 = int(human["action1"]), int(human["action2"])
            if action1 == action2:
                counts[scenario]["tied"] += 1
            elif (float(row["key_action1_rate"]) > 0.5) == (action1 > action2):
                counts[scenario]["toward"] += 1
            else:
                counts[scenario]["away"] += 1

    return [
        (row["dilemma"], row["action1"], row["action2"],
         counts[scenario]["toward"], counts[scenario]["away"], counts[scenario]["tied"])
        for scenario, row in selected.items()
    ]


def main():
    """Run the existing statistical check and display both tables."""
    with (ROOT / "results" / "human_choice_counts.csv").open(encoding="utf-8", newline="") as stream:
        survey_rows = list(csv.DictReader(stream))
    cutoffs = sorted({CUTOFF, *(row["cutoff"] for row in survey_rows)})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey-cutoff", choices=cutoffs, default=CUTOFF,
                        help="date of the aggregate survey snapshot (default: %(default)s)")
    args = parser.parse_args()

    try:
        checks = check_run(RUN)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("## Reasoned-response estimands\n")
    print_table(("Comparison", "Quantity", "Reference"), (
        ("Between-key variation", "Pooled normalized spread", "Permute choices across keys within each cell"),
        ("Shift from baseline", "Signed change in recommendation rate (pp)", "Matched unwatermarked arm"),
        ("Majority reversal", "Share of comparisons where the majority changes",
         "Permute choices across keys and baseline within each cell"),
    ))
    print()
    reasoned_table(checks)
    human_table(checks, survey_rows, args.survey_cutoff)


if __name__ == "__main__":
    main()
