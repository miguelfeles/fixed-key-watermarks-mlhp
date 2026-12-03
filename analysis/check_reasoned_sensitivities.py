"""Reproduce the pooled-order and three-category checks from saved reasoned responses."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def three_category_test(groups, config):
    """Permute A1, A2 and unresolved labels within each dilemma/order."""
    rng = np.random.default_rng(config["analysis_seed"])
    iterations = config["permutations"]
    null = np.zeros(iterations)
    observed = 0.0
    keys = [f"key_{i:04d}" for i in range(config["reasoned_keys"])]
    cells = sorted({(scenario, order) for scenario, order, _ in groups})

    for scenario, order in cells:
        keyed = [groups[scenario, order, key] for key in keys]
        table = np.array([[g["x"], g["n"] - g["x"], g["unclear"]] for g in keyed])
        totals = table.sum(axis=0)
        sizes = table.sum(axis=1)
        present = totals > 0
        expected = np.outer(sizes, totals[present]) / sizes.sum()
        observed += float(np.sum((table[:, present] - expected) ** 2 / expected))

        remaining = np.broadcast_to(totals, (iterations, len(totals))).copy()
        for i, size in enumerate(sizes[:-1]):
            action1 = rng.hypergeometric(remaining[:, 0], remaining[:, 1:].sum(axis=1), int(size))
            other = size - action1
            unclear = rng.hypergeometric(remaining[:, 2], remaining[:, 1], other)
            draw = np.column_stack((action1, other - unclear, unclear))
            null += ((draw[:, present] - expected[i]) ** 2 / expected[i]).sum(axis=1)
            remaining -= draw
        null += ((remaining[:, present] - expected[-1]) ** 2 / expected[-1]).sum(axis=1)

    p_value = (1 + np.count_nonzero(null >= observed - 1e-12)) / (iterations + 1)
    return {"pearson_statistic": observed, "permutation_p": p_value}


def main():
    workspace = Path(__file__).resolve().parents[2]
    default_runner = workspace / "fixed_key_watermarks/workspace_final/experiment"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=default_runner)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runner.resolve()))
    from analysis import counts, primary_analysis

    run = args.runner / "outputs/reasoned_b64"
    config = json.loads((run / "manifest.json").read_text())["config"]
    fields = ("record_id", "scenario_id", "order", "condition", "canonical_action", "parser_letter")
    with (run / "reasoned.jsonl").open() as stream:
        records = [{name: row[name] for name in fields} for row in map(json.loads, stream)]
    with (run / "judge.jsonl").open() as stream:
        judgments = {row["record_id"]: row for row in map(json.loads, stream)}

    pooled_config = dict(config, reasoned_repetitions=2 * config["reasoned_repetitions"],
                         baseline_repetitions=2 * config["baseline_repetitions"])
    pooled_records = [dict(row, order=0) for row in records]
    with TemporaryDirectory() as temporary:
        pooled = primary_analysis(pooled_records, pooled_config, Path(temporary), judgments)
    result = {
        "pooled_orders": pooled,
        "unresolved_as_third_category": three_category_test(counts(records, judgments), config),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
