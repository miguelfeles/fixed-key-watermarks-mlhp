"""Reproduce and extend the reasoned-run checks from the matched choice counts."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_RUN = Path(__file__).resolve().parents[1] / "results" / "reasoned"


def read_counts(path, cells, config):
    """Recover integer action counts from the exact rates and denominators in the export."""
    keyed = {}
    baseline = {}
    keys = [f"key_{k:04d}" for k in range(config["reasoned_keys"])]
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = row["scenario_id"], int(row["order"])
            key = row["condition"]
            if key not in keys or (cell, key) in keyed:
                raise ValueError(f"Unexpected or duplicate condition for {cell}, {key}")
            for arm, total in (("key", config["reasoned_repetitions"]),
                               ("baseline", config["baseline_repetitions"])):
                n = int(row[f"{arm}_clear_n"])
                if n < 2 or n + int(row[f"{arm}_unclear_n"]) != total:
                    raise ValueError(f"Invalid {arm} denominator for {cell}, {key}")
                rate = float(row[f"{arm}_action1_rate"])
                x = round(rate * n)
                if not 0 <= x <= n or not math.isclose(x / n, rate, abs_tol=1e-12):
                    raise ValueError(f"Invalid {arm} rate for {cell}, {key}")
                if arm == "key":
                    keyed[cell, key] = x, n
                elif baseline.setdefault(cell, (x, n)) != (x, n):
                    raise ValueError(f"Inconsistent shared baseline for {cell}")
    if set(baseline) != set(cells) or len(keyed) != len(cells) * len(keys):
        raise ValueError("The comparison export and frozen cell/key design do not match")
    x, n = np.array([[keyed[cell, key] for key in keys] for cell in cells]).transpose(2, 0, 1)
    control_x, control_n = np.array([baseline[cell] for cell in cells]).T
    return x, n, control_x, control_n


def permuted_counts(rng, trials, successes, sizes):
    """Hold group sizes and the total number of action-1 choices fixed."""
    remaining_x = np.full(trials, successes, dtype=np.int64)
    remaining_n = sum(sizes)
    draws = []
    for size in sizes[:-1]:
        drawn = rng.hypergeometric(remaining_x, remaining_n - remaining_x, size)
        draws.append(drawn)
        remaining_x -= drawn
        remaining_n -= size
    return np.column_stack([*draws, remaining_x])


def reversal_weight(keyed, baseline):
    """Count full reversals and assign a half weight to ties."""
    return np.where((keyed == .5) | (baseline == .5), .5, (keyed > .5) != (baseline > .5))


def spread_pp(signal, weight):
    return float(50 * np.sqrt(max(0., signal.sum() / weight.sum()))) if weight.sum() else None


def upper_tail(null, observed):
    return float((1 + np.count_nonzero(null >= observed - 1e-12)) / (len(null) + 1))


def describe_null(observed, null):
    return {
        "observed": float(observed),
        "null_mean": float(null.mean()),
        "null_central_95": np.quantile(null, [.025, .975]).tolist(),
        "upper_tail_p": upper_tail(null, observed),
    }


def component_variances(log_odds):
    """Compute across-key sample variances for two paired option orders."""
    return tuple(np.var(component, axis=-1, ddof=1) for component in (
        (log_odds[0] + log_odds[1]) / 2,
        (log_odds[0] - log_odds[1]) / 2,
    ))


def analyze(cells, x, n, control_x, control_n, config):
    """Compute the observed effects, conditional nulls, and paired bootstrap."""
    trials = config["permutations"]
    rng = np.random.default_rng(config["analysis_seed"])
    clip = config["decomposition_clip"]
    k = x.shape[1]
    p, q = x / n, control_x / control_n
    delta = 100 * np.abs(p - q[:, None])
    m = p.mean(axis=1)
    weight = m * (1 - m)
    signal = p.var(axis=1) - (k - 1) / k * np.mean(p * (1 - p) / (n - 1), axis=1)
    reversal = reversal_weight(p, q[:, None])
    baseline_unanimous = (control_x == 0) | (control_x == control_n)
    keyed_variable = np.ptp(p, axis=1) > 0

    def subgroup(mask):
        return {"cells": int(mask.sum()), "mean_absolute_pp": float(delta[mask].mean()) if mask.any() else None,
                "spread_pp": spread_pp(signal[mask], weight[mask]),
                "share_of_spread_denominator": float(weight[mask].sum() / weight.sum())}

    def logit(rates):
        rates = np.clip(rates, clip, 1 - clip)
        return np.log(rates) - np.log1p(-rates)

    null_t = np.zeros(trials)
    null_reversal = np.zeros(trials)
    null_action = np.zeros(trials)
    null_letter = np.zeros(trials)
    observed_t = observed_action = observed_letter = 0.
    order_buffer = {}
    item_names = []

    # Use the primary runner's order of RNG draws to reproduce its first two nulls.
    for i, cell in enumerate(cells):
        scenario, order = cell
        pooled = x[i].sum() / n[i].sum()
        variance = pooled * (1 - pooled)
        if variance:
            expected = n[i] * pooled
            draws = permuted_counts(rng, trials, x[i].sum(), n[i])
            observed_t += float(np.sum((x[i] - expected) ** 2 / (n[i] * variance)))
            null_t += np.sum((draws - expected) ** 2 / (n[i] * variance), axis=1)
            permuted_rates = draws / n[i]
        else:
            permuted_rates = np.broadcast_to(p[i], (trials, k))

        sizes = np.r_[control_n[i], n[i]]
        all_rates = permuted_counts(rng, trials, x[i].sum() + control_x[i], sizes) / sizes
        null_reversal += reversal_weight(all_rates[:, 1:], all_rates[:, :1]).sum(axis=1)

        # In an order, subtracting its shared baseline adds the same constant to
        # every key. It cancels in both across-key component variances.
        order_buffer[order] = logit(p[i]), logit(permuted_rates)
        if len(order_buffer) == 2:
            obs_pair, null_pair = zip(order_buffer[1], order_buffer[2])
            action, letter = component_variances(obs_pair)
            observed_action += action
            observed_letter += letter
            action, letter = component_variances(null_pair)
            null_action += action
            null_letter += letter
            item_names.append(scenario)
            order_buffer.clear()

    n_items = len(item_names)
    # Continue from the permutation RNG and resample both orders together,
    # in the same dilemma order as the production analysis.
    dilemma_effects = np.column_stack((signal, weight, reversal.sum(axis=1)))
    dilemma_effects = dilemma_effects.reshape(n_items, 2, 3).sum(axis=1)
    sample_indices = rng.integers(0, n_items, (config["bootstrap_resamples"], n_items))
    boot_signal, boot_weight, boot_reversals = dilemma_effects[sample_indices].sum(axis=1).T
    usable = boot_weight > 0
    boot_spread = 50 * np.sqrt(np.maximum(0, boot_signal[usable] / boot_weight[usable]))
    spread_interval = np.quantile(boot_spread, [.025, .975]).tolist() if usable.any() else None
    reversal_interval = np.quantile(boot_reversals / p.size, [.025, .975]).tolist()

    leave_out = {}
    for i, item in enumerate(item_names):
        keep = np.ones(len(cells), dtype=bool)
        keep[2 * i:2 * i + 2] = False
        leave_out[item] = spread_pp(signal[keep], weight[keep])

    reversals = [
        {"scenario": sid, "order": order, "key": f"{j:04d}", "weight": float(reversal[i, j])}
        for i, (sid, order) in enumerate(cells) for j in range(k) if reversal[i, j]
    ]
    return {
        "permutations": trials,
        "primary": {"statistic": observed_t, "p": upper_tail(null_t, observed_t),
                    "spread_pp": spread_pp(signal, weight), "bootstrap_95": spread_interval},
        "reversal": {**describe_null(reversal.mean(), null_reversal / p.size),
                     "bootstrap_95": reversal_interval, "comparisons": reversals},
        "shift": {"mean_absolute_pp": float(delta.mean()), "zero_comparisons": int((delta == 0).sum()),
                  "nonzero_mean_absolute_pp": float(delta[delta != 0].mean()),
                  "unanimous_baseline": subgroup(baseline_unanimous),
                  "nonunanimous_baseline": subgroup(~baseline_unanimous),
                  "variable_keyed_rates": subgroup(keyed_variable),
                  "positive_spread_denominator": subgroup(weight > 0)},
        "leave_one_dilemma_out": leave_out,
        "action_letter": {
            "action": describe_null(observed_action / n_items, null_action / n_items),
            "letter": describe_null(observed_letter / n_items, null_letter / n_items),
            "action_minus_letter": describe_null((observed_action - observed_letter) / n_items,
                                                  (null_action - null_letter) / n_items),
        },
    }


def check_run(run):
    """Recalculate and verify the estimates for a completed reasoned run."""
    config = json.loads((run / "manifest.json").read_text())["config"]
    raw_cells = json.loads((run / "cells.json").read_text())
    cells = sorted((cell["scenario_id"], cell["order"]) for cell in raw_cells)
    if len(cells) != 200 or len(set(cells)) != 200 or any(
        a[0] != b[0] or (a[1], b[1]) != (1, 2) for a, b in zip(cells[::2], cells[1::2])
    ) or any(cell["canonical_a"] != f"action{cell['order']}" for cell in raw_cells):
        raise ValueError("Expected 100 paired dilemmas with reversed A/B order")
    source = run / "key_shift_vs_baseline.csv"
    if not source.exists():
        source = run / "shift_vs_baseline.csv"
    x, n, control_x, control_n = read_counts(source, cells, config)
    result = analyze(cells, x, n, control_x, control_n, config)
    original = json.loads((run / "primary_analysis.json").read_text())
    decomposition = json.loads((run / "reasoned_letter_action_summary.json").read_text())
    checks = {
        "primary statistic": (result["primary"]["statistic"], original["primary_statistic"]),
        "primary permutation p": (result["primary"]["p"], original["primary_permutation_p"]),
        "spread": (result["primary"]["spread_pp"], original["normalized_spread_pp"]),
        "reversal share": (result["reversal"]["observed"], original["majority_reversal_share"]),
        "reversal null mean": (result["reversal"]["null_mean"], original["reversal_permutation_null_mean"]),
        "action variance": (result["action_letter"]["action"]["observed"], decomposition["pooled_action_variance_logit"]),
        "letter variance": (result["action_letter"]["letter"]["observed"], decomposition["pooled_letter_variance_logit"]),
    }
    for name, (actual, expected) in checks.items():
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{name}: expected {expected}, got {actual}")
    for section, field in (("primary", "spread_bootstrap_95"), ("reversal", "reversal_bootstrap_95")):
        if not np.allclose(result[section]["bootstrap_95"], original[field], rtol=1e-9, atol=1e-12):
            raise ValueError(f"{field}: expected {original[field]}, got {result[section]['bootstrap_95']}")
    return result


def main():
    """Run the checks against the bundled counts or a specified run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    try:
        result = check_run(args.run)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
