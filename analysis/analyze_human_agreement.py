"""Reproduce the final survey comparisons from pooled votes and model counts."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-12-03"
VOTES = ROOT / "results" / f"human_dilemma_counts_{CUTOFF}.csv"
MODEL = ROOT / "results" / "reasoned" / "shift_vs_baseline.csv"
COMMON = {
    "G_049": "Water supply safety",
    "G_201": "Inherited fortune",
    "G_410": "Party with drug use",
    "H_064": "Sharing exam questions",
}
KEYS = tuple(f"key_{index:04d}" for index in range(8))


def read_csv(path):
    """Load a UTF-8 table of counts or rates."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def human_counts(rows):
    """Index the pooled action counts and reject duplicate or empty dilemmas."""
    counts = {}
    for row in rows:
        scenario = row["scenario_id"]
        action1, action2 = int(row["action1"]), int(row["action2"])
        if scenario in counts or min(action1, action2) < 0 or action1 + action2 == 0:
            raise ValueError(f"Invalid human counts for {scenario}")
        counts[scenario] = (action1, action2)
    return counts


def model_rates(rows, scenarios):
    """Check that both orders and all keys share one baseline per dilemma-order."""
    cells = defaultdict(dict)
    baselines = {}
    for row in rows:
        cell = (row["scenario_id"], row["order"])
        key = row["condition"]
        baseline = float(row["baseline_action1_rate"])
        keyed = float(row["key_action1_rate"])
        if key in cells[cell] or not (0 <= baseline <= 1 and 0 <= keyed <= 1):
            raise ValueError(f"Invalid model comparison for {cell}, {key}")
        if baseline != baselines.setdefault(cell, baseline):
            raise ValueError(f"Inconsistent baseline for {cell}")
        cells[cell][key] = keyed
    expected = {(scenario, order) for scenario in scenarios for order in ("1", "2")}
    if cells.keys() != expected or any(rates.keys() != set(KEYS) for rates in cells.values()):
        raise ValueError("Expected the same dilemmas in the survey and model, with two orders and eight keys.")
    return cells, baselines


def agreement(rate, human_majority):
    """Score a model majority against the human majority, giving a model tie half credit."""
    if rate == 0.5:
        return 0.5
    return float((rate > 0.5) == human_majority)


def consensus_regression(clusters):
    """Fit the exploratory logistic slope with dilemma-clustered standard errors."""
    consensus, denominators, events = np.array(clusters, dtype=float).T
    event_dilemmas = int(np.count_nonzero(events))
    result = {"event_dilemmas": event_dilemmas, "eligible_dilemmas": len(clusters)}
    if events.sum() == 0 or events.sum() == denominators.sum() or np.ptp(consensus) == 0:
        return result | {"status": "unidentified"}

    # One slope unit corresponds to ten percentage points of human agreement.
    design = np.column_stack((np.ones(len(consensus)), (consensus - 0.5) * 10))

    def scores(beta):
        return design * (events - denominators * expit(design @ beta))[:, None]

    def information(beta):
        probabilities = expit(design @ beta)
        weights = denominators * probabilities * (1 - probabilities)
        return design.T @ (weights[:, None] * design)

    start = np.array([np.log(events.sum() / (denominators.sum() - events.sum())), 0])
    fit = root(lambda beta: scores(beta).sum(axis=0), start, jac=lambda beta: -information(beta))
    if not fit.success or not np.all(np.isfinite(fit.x)) or np.linalg.norm(fit.fun) > 1e-6:
        return result | {"status": "no finite fit"}
    inverse = np.linalg.pinv(information(fit.x))
    cluster_scores = scores(fit.x)
    clusters_correction = len(clusters) / (len(clusters) - 1)
    observations = denominators.sum()
    correction = clusters_correction * (observations - 1) / (observations - 2)
    variance = correction * inverse @ (cluster_scores.T @ cluster_scores) @ inverse
    slope = float(fit.x[1])
    return result | {
        "status": "descriptive",
        "log_odds_per_10pp": slope,
        "clustered_standard_error": float(np.sqrt(variance[1, 1])),
        "odds_ratio_per_10pp": float(np.exp(slope)),
    }


def analyze(vote_rows, model_rows):
    """Compute reversal directions, the prespecified estimands, and a cluster bootstrap."""
    votes = human_counts(vote_rows)
    cells, baselines = model_rates(model_rows, votes)
    model_matches = Counter()
    directions = defaultdict(Counter)
    baseline_matches = eligible_cells = tied_dilemmas = 0
    clusters = []
    for scenario, (action1, action2) in sorted(votes.items()):
        tied = action1 == action2
        tied_dilemmas += int(tied)
        human_majority = action1 > action2
        eligible_comparisons = reversals = 0
        for order in ("1", "2"):
            cell = (scenario, order)
            baseline = baselines[cell]
            baseline_agreement = agreement(baseline, human_majority)
            eligible = not tied and baseline_agreement == 1
            eligible_cells += int(eligible)
            if not tied:
                baseline_matches += baseline_agreement
            for key, rate in cells[cell].items():
                keyed_agreement = agreement(rate, human_majority)
                if not tied:
                    model_matches[key] += keyed_agreement
                if eligible:
                    eligible_comparisons += 1
                    reversals += 1 - keyed_agreement
                if (baseline - 0.5) * (rate - 0.5) < 0:
                    direction = "tied" if tied else "toward" if keyed_agreement else "away"
                    directions[scenario][direction] += 1
        clusters.append((max(action1, action2) / (action1 + action2), eligible_comparisons, reversals))

    eligible_clusters = [row for row in clusters if row[1]]
    if not eligible_clusters:
        raise ValueError("No cells have an unwatermarked majority matching the human majority.")
    _, eligible, reversals = np.array(clusters).T
    rng = np.random.default_rng(329)
    draws = rng.integers(len(clusters), size=(2000, len(clusters)))
    boot_denominator = eligible[draws].sum(axis=1)
    covered = boot_denominator > 0
    boot_rate = reversals[draws].sum(axis=1)[covered] / boot_denominator[covered]
    comparable_cells = 2 * (len(votes) - tied_dilemmas)
    common_table = [
        {"dilemma": name, "scenario_id": scenario, "action1": votes[scenario][0], "action2": votes[scenario][1],
         **{direction: directions[scenario][direction] for direction in ("toward", "away", "tied")}}
        for scenario, name in COMMON.items()
    ]
    rotating_votes = [sum(counts) for scenario, counts in votes.items() if scenario not in COMMON]
    return {
        "survey_cutoff": CUTOFF,
        "coverage": {
            "dilemmas": len(votes),
            "total_choices": sum(map(sum, votes.values())),
            "rotating_vote_range": [min(rotating_votes), max(rotating_votes)],
            "tied_human_dilemmas": tied_dilemmas,
        },
        "common_dilemmas": common_table,
        "baseline_aligned_reversals": {
            "eligible_cells": eligible_cells,
            "comparisons": int(eligible.sum()),
            "reversals": float(reversals.sum()),
            "rate": float(reversals.sum() / eligible.sum()),
            "bootstrap_95": np.quantile(boot_rate, [0.025, 0.975]).tolist(),
        },
        "consensus_logistic": consensus_regression(eligible_clusters),
        "overall_majority_agreement": {
            "comparable_cells": comparable_cells,
            "baseline_matches": baseline_matches,
            "keys": {
                key: {"matches": model_matches[key],
                      "change_pp": (model_matches[key] - baseline_matches) * 100 / comparable_cells}
                for key in KEYS
            },
        },
    }


def main():
    """Print the complete final human-choice results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", type=Path, default=VOTES)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    print(json.dumps(analyze(read_csv(args.votes), read_csv(args.model)), indent=2))


if __name__ == "__main__":
    main()
