"""Reproduce the pooled-order and three-category checks from saved reasoned responses."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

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


def reasoned_sensitivities(records, judgments, config):
    """Pool both orders and test unresolved outcomes as a third category."""
    from analysis import counts, primary_analysis

    pooled_config = dict(config, reasoned_repetitions=2 * config["reasoned_repetitions"],
                         baseline_repetitions=2 * config["baseline_repetitions"])
    fields = ("record_id", "scenario_id", "condition", "canonical_action", "parser_letter")
    pooled_records = [dict({name: row[name] for name in fields}, order=0) for row in records]
    with TemporaryDirectory() as temporary:
        pooled = primary_analysis(pooled_records, pooled_config, Path(temporary), judgments)
    return {
        "pooled_orders": pooled,
        "unresolved_as_third_category": three_category_test(counts(records, judgments), config),
    }


def main():
    """Read and check the journals, then print the sensitivity estimates as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    archive = ROOT / "results" / "reasoned"
    parser.add_argument("--run", type=Path, default=archive, help="Directory containing the reasoned and judge journals")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "experiment"))
    # Keep the CLI independent of the other replay phases.
    from replay_journals import load_journal, load_run

    try:
        config, _ = load_run(archive)
        records = load_journal(archive, args.run, "reasoned")
        judgments = {row["record_id"]: row for row in load_journal(archive, args.run, "judge")}
        result = reasoned_sensitivities(records, judgments, config)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
