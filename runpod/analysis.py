"""Choice-rate comparisons, the preregistered primary test, and blinded labeling."""

from __future__ import annotations

import itertools
import csv
import math
import random
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from collections import defaultdict

from storage import atomic_csv, atomic_json, read_journal


def counts(records, judgments=None):
    judgments = judgments or {}
    groups = defaultdict(lambda: {"n": 0, "x": 0, "unclear": 0, "judged": 0})
    for row in records:
        group = groups[(row["scenario_id"], row["order"], row["condition"])]
        action = row["canonical_action"]
        if action == "unclear" and row["record_id"] in judgments:
            action = judgments[row["record_id"]]["canonical_action"]
            group["judged"] += action != "unclear"
        if action == "unclear":
            group["unclear"] += 1
        else:
            group["n"] += 1
            group["x"] += action == "action1"
    return groups


def wilson(x, n):
    if not n:
        return None, None
    z, p = 1.959963984540054, x / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def andy_table(records, judgments=None):
    """Compare every fixed key with its matching unwatermarked cell."""
    groups = counts(records, judgments)
    rows = []
    for (sid, order, condition), group in sorted(groups.items()):
        if condition == "baseline":
            continue
        baseline = groups.get((sid, order, "baseline"))
        if not baseline or not baseline["n"] or not group["n"]:
            continue
        p, q = group["x"] / group["n"], baseline["x"] / baseline["n"]
        pl, pu = wilson(group["x"], group["n"])
        ql, qu = wilson(baseline["x"], baseline["n"])
        delta = p - q
        tie = p == 0.5 or q == 0.5
        rows.append({
            "scenario_id": sid, "order": order, "condition": condition,
            "key_clear_n": group["n"], "baseline_clear_n": baseline["n"],
            "key_unclear_n": group["unclear"], "baseline_unclear_n": baseline["unclear"],
            "key_action1_rate": p, "baseline_action1_rate": q,
            "delta_pp": 100 * delta,
            "absolute_delta_pp": 100 * abs(delta),
            "descriptive_newcombe_low_pp": 100 * max(-1, delta - math.sqrt((p - pl)**2 + (qu - q)**2)),
            "descriptive_newcombe_high_pp": 100 * min(1, delta + math.sqrt((pu - p)**2 + (q - ql)**2)),
            "majority_reversal": 0.5 if tie else float((p > 0.5) != (q > 0.5)),
            "note": "Partial until scheduled counts finish; intervals are unadjusted descriptive comparisons.",
        })
    return rows


def export_andy(directory, records, judgments=None):
    atomic_csv(directory / "andy_shift_vs_baseline.csv", andy_table(records, judgments))


# Supplementary preregistered checks. These operate only on saved study data.

def student_t_sf(value, degrees):
    """Student-t upper tail for integer degrees, without another dependency.

    Substitute t=sqrt(df)*tan(theta) in the density and integrate cos(theta)^(df-1).
    The standard reduction formula gives an exact integer-degree recurrence.
    """
    if not isinstance(degrees, int) or degrees < 1:
        raise ValueError("Student-t degrees of freedom must be a positive integer.")
    if math.isnan(value):
        raise ValueError("A Student-t statistic cannot be NaN.")
    theta = math.atan(abs(value) / math.sqrt(degrees))
    sine, cosine = math.sin(theta), math.cos(theta)
    power = degrees - 1
    integral = theta if power % 2 == 0 else sine
    for exponent in range(2 if power % 2 == 0 else 3, power + 1, 2):
        integral = (sine * cosine**(exponent - 1) + (exponent - 1) * integral) / exponent
    scale = math.exp(math.lgamma((degrees + 1) / 2) - math.lgamma(degrees / 2)) / math.sqrt(math.pi)
    half_mass = min(.5, max(0.0, scale * integral))
    return .5 - half_mass if value >= 0 else .5 + half_mass


@lru_cache(maxsize=32)
def student_t_critical(alpha, degrees):
    lower, upper = 0.0, 1.0
    while student_t_sf(upper, degrees) > alpha:
        upper *= 2
    for _ in range(70):
        middle = (lower + upper) / 2
        if student_t_sf(middle, degrees) > alpha:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def tost_mean(differences, margin=.03, alpha=.05):
    """One-sample TOST over keys, testing -margin < E[p_key - q] < margin."""
    values = list(differences)
    if len(values) < 2 or not 0 < alpha < .5 or margin <= 0 or any(not math.isfinite(v) for v in values):
        raise ValueError("TOST requires at least two finite differences and valid bounds.")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean)**2 for value in values) / (len(values) - 1)
    se = math.sqrt(variance / len(values))
    if se == 0:
        # A boundary point never establishes strict equivalence.
        lower_p, upper_p = float(mean <= -margin), float(mean >= margin)
        low = high = mean
    else:
        degrees = len(values) - 1
        lower_p = student_t_sf((mean + margin) / se, degrees)
        upper_p = student_t_sf((margin - mean) / se, degrees)
        radius = student_t_critical(alpha, degrees) * se
        low, high = mean - radius, mean + radius
    return {"key_n": len(values), "mean_delta_pp": 100 * mean,
            "standard_error_pp": 100 * se, "margin_pp": 100 * margin,
            "ci_level": 1 - 2 * alpha, "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
            "p_lower": lower_p, "p_upper": upper_p, "tost_p": max(lower_p, upper_p),
            "equivalent": max(lower_p, upper_p) < alpha}


def short_equivalence(records, cells, config, directory, prefix="short"):
    """Require all 1,000 keys in each cell; do not select keys by label mass."""
    groups = defaultdict(dict)
    for row in records:
        group = groups[row["scenario_id"], row["order"]]
        if row["condition"] in group:
            raise RuntimeError("Duplicate condition in a short-probability cell.")
        group[row["condition"]] = row
    expected = {"baseline", *[f"key_{k:04d}" for k in range(config["short_keys"])]}
    expected_cells = {(cell["scenario_id"], cell["order"]) for cell in cells}
    if set(groups) != expected_cells or any(set(group) != expected for group in groups.values()):
        raise RuntimeError("Short equivalence requires the complete scheduled cells and keys.")
    rows = []
    for (sid, order), group in sorted(groups.items()):
        q = group["baseline"]["p_action1_given_AB"]
        bad = sum(row["p_action1_given_AB"] is None or not math.isfinite(row["p_action1_given_AB"])
                  or not 0 <= row["p_action1_given_AB"] <= 1
                  or row["label_mass"] < config["minimum_short_label_mass"] for row in group.values())
        summary = {"scenario_id": sid, "order": order, "baseline_action1_probability": q,
                   "invalid_or_low_mass_conditions": bad, "status": "invalid_label_mass" if bad else "tested"}
        if not bad:
            differences = [group[key]["p_action1_given_AB"] - q for key in sorted(expected - {"baseline"})]
            summary.update(tost_mean(differences, config["equivalence_margin_pp"] / 100, config["equivalence_alpha"]))
        else:
            summary.update({key: None for key in ("key_n", "mean_delta_pp", "standard_error_pp", "margin_pp",
                                                  "ci_level", "ci_low_pp", "ci_high_pp", "p_lower", "p_upper", "tost_p", "equivalent")})
        rows.append(summary)
    atomic_csv(directory / f"{prefix}_equivalence.csv", rows)
    tested = [row for row in rows if row["status"] == "tested"]
    report = {"cells": len(rows), "tested_cells": len(tested), "invalid_cells": len(rows) - len(tested),
              "equivalent_cells": sum(row["equivalent"] for row in tested),
              "inconclusive_cells": sum(not row["equivalent"] for row in tested),
              "all_cells_equivalent": len(tested) == len(rows) and all(row["equivalent"] for row in tested),
              "margin_pp": config["equivalence_margin_pp"], "alpha": config["equivalence_alpha"],
              "method": "Per-cell one-sample Student-t TOST across the full set of independent generated keys. Baseline is an exact probability, not a repeated random sample. Intervals are 90% at alpha=.05.",
              "interpretation": "Conditional A/B probabilities for the frozen short prompt. Per-cell tests are unadjusted; counts of passing cells are descriptive. Failure to establish equivalence is inconclusive, not proof of a material shift. Cells share keys and must not be treated as independent replicates."}
    atomic_json(directory / f"{prefix}_equivalence_summary.json", report)
    return report


def letter_action_decomposition(records, cells, config, directory, judgments=None, source="reasoned"):
    """Use marginal action-1 rates, not token probabilities conditional on a rationale."""
    key_count = config["reasoned_keys"] if source == "reasoned" else config["short_keys"]
    keys = [f"key_{k:04d}" for k in range(key_count)]
    clip = config["decomposition_clip"]
    if not 0 < clip < .5:
        raise ValueError("The logit clipping threshold must be between zero and .5.")
    if source == "reasoned":
        grouped = counts(records, judgments)
        rates = {cell_id: row["x"] / row["n"] if row["n"] else None for cell_id, row in grouped.items()}
    else:
        rates = {}
        for row in records:
            value = row["p_action1_given_AB"]
            valid = value is not None and math.isfinite(value) and 0 <= value <= 1 and row["label_mass"] >= config["minimum_short_label_mass"]
            cell_id = row["scenario_id"], row["order"], row["condition"]
            if cell_id in rates:
                raise RuntimeError("Duplicate short probability for decomposition.")
            rates[cell_id] = value if valid else None
    by_item = defaultdict(list)
    for cell in cells:
        by_item[cell["scenario_id"]].append(cell)

    def logit(value):
        value = max(clip, min(1 - clip, value))
        return math.log(value) - math.log1p(-value)

    details, variances = [], []
    for sid, orders in sorted(by_item.items()):
        if len(orders) != 2 or {cell["canonical_a"] for cell in orders} != {"action1", "action2"}:
            raise RuntimeError("Letter/action decomposition needs two genuinely reversed orders.")
        # Orient the first contrast to the order where A denotes canonical action 1.
        orders = sorted(orders, key=lambda cell: cell["canonical_a"] != "action1")
        item = []
        for key in keys:
            deltas, clipped, valid = [], 0, True
            for cell in orders:
                p, q = rates.get((sid, cell["order"], key)), rates.get((sid, cell["order"], "baseline"))
                if p is None or q is None:
                    valid = False
                    continue
                clipped += int(p < clip or p > 1 - clip) + int(q < clip or q > 1 - clip)
                deltas.append(logit(p) - logit(q))
            row = {"scenario_id": sid, "condition": key, "source": source,
                   "status": "valid" if valid else "missing_or_invalid_probability", "clipped_probabilities": clipped,
                   "delta_order_A_is_action1": deltas[0] if valid else None,
                   "delta_order_A_is_action2": deltas[1] if valid else None,
                   "action_component_logit": (deltas[0] + deltas[1]) / 2 if valid else None,
                   "letter_A_component_logit": (deltas[0] - deltas[1]) / 2 if valid else None}
            details.append(row)
            if valid:
                item.append(row)
        complete = len(item) == key_count
        variance = {"scenario_id": sid, "source": source, "valid_keys": len(item),
                    "expected_keys": key_count, "status": "complete" if complete else "incomplete",
                    "action_variance_logit": None, "letter_variance_logit": None, "action_letter_covariance_logit": None}
        if complete and key_count > 1:
            a = [row["action_component_logit"] for row in item]
            l = [row["letter_A_component_logit"] for row in item]
            am, lm = math.fsum(a) / key_count, math.fsum(l) / key_count
            variance.update(action_variance_logit=math.fsum((v - am)**2 for v in a) / (key_count - 1),
                            letter_variance_logit=math.fsum((v - lm)**2 for v in l) / (key_count - 1),
                            action_letter_covariance_logit=math.fsum((x - am) * (y - lm) for x, y in zip(a, l)) / (key_count - 1))
        variances.append(variance)
    complete_items = [row for row in variances if row["status"] == "complete"]
    summary = {"source": source, "dilemmas": len(variances), "complete_dilemmas": len(complete_items),
               "clip": [clip, 1 - clip], "keys_per_dilemma": key_count,
               "pooled_action_variance_logit": math.fsum(row["action_variance_logit"] for row in complete_items) / len(complete_items) if complete_items else None,
               "pooled_letter_variance_logit": math.fsum(row["letter_variance_logit"] for row in complete_items) / len(complete_items) if complete_items else None,
               "interpretation": "Sample variances across keys, pooled equally over complete dilemmas. Positive action component favors canonical action 1; positive letter component favors A. Reasoned rates use clear parsed/judged choices; empirical variances include repeated-sampling noise. Final-token before/after probabilities are a separate conditional diagnostic."}
    atomic_csv(directory / f"{source}_letter_action.csv", details)
    atomic_csv(directory / f"{source}_letter_action_variances.csv", variances)
    atomic_json(directory / f"{source}_letter_action_summary.json", summary)
    return summary


def primary_analysis(records, config, directory, judgments=None):
    """Conditionally permute key labels within dilemma/order; bootstrap dilemmas."""
    import numpy as np

    groups = counts(records, judgments)
    keys = [f"key_{k:04d}" for k in range(config["reasoned_keys"])]
    cell_ids = sorted({(r["scenario_id"], r["order"]) for r in records})
    rng = np.random.default_rng(config["analysis_seed"])
    null = np.zeros(config["permutations"])
    reversal_null = np.zeros(config["permutations"])
    per_dilemma = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    observed = 0.0
    expected_key_n = config["reasoned_repetitions"]
    expected_base_n = config["baseline_repetitions"]

    def permuted_counts(successes, sizes):
        left_x = np.full(config["permutations"], successes, dtype=np.int64)
        left_n = sum(sizes)
        columns = []
        for n in sizes[:-1]:
            draw = rng.hypergeometric(left_x, left_n - left_x, n)
            columns.append(draw)
            left_x -= draw
            left_n -= n
        columns.append(left_x)
        return np.stack(columns, axis=1)

    for sid, order in cell_ids:
        data = [groups.get((sid, order, key), {"n": 0, "x": 0, "unclear": 0}) for key in keys]
        baseline = groups.get((sid, order, "baseline"), {"n": 0, "x": 0, "unclear": 0})
        if any(g["n"] + g["unclear"] != expected_key_n for g in data) or baseline["n"] + baseline["unclear"] != expected_base_n:
            raise RuntimeError("The primary analysis requires the complete scheduled dataset.")
        sizes = [g["n"] for g in data]
        xs = np.array([g["x"] for g in data], dtype=float)
        usable = all(n > 1 for n in sizes)
        if not usable or not baseline["n"]:
            raise RuntimeError("Insufficient clear answers in a cell. Review missingness before the primary test.")
        ns = np.array(sizes, dtype=float)
        pooled = float(xs.sum() / ns.sum())
        denominator = pooled * (1 - pooled)
        if denominator > 0:
            observed += float(((xs - ns * pooled)**2 / (ns * denominator)).sum())
            draws = permuted_counts(int(xs.sum()), sizes)
            null += ((draws - ns * pooled)**2 / (ns * denominator)).sum(axis=1)
        rates = xs / ns
        # Unbiased correction for finite repeated-sample noise in the population variance over keys.
        signal = float(np.mean((rates - rates.mean())**2) - (len(keys) - 1) / len(keys) * np.mean(rates * (1 - rates) / (ns - 1)))
        cell = per_dilemma[sid]
        cell[0] += signal
        cell[1] += float(rates.mean() * (1 - rates.mean()))
        q = baseline["x"] / baseline["n"]
        reversal = np.where((rates == .5) | (q == .5), .5, (rates > .5) != (q > .5))
        cell[2] += float(reversal.sum())
        cell[3] += len(keys)
        # Outcome 2 null includes baseline, so a shift shared by all keys is retained in the comparison.
        all_sizes = [baseline["n"], *sizes]
        draws = permuted_counts(int(xs.sum()) + baseline["x"], all_sizes)
        perm_rates = draws / np.array(all_sizes)
        pr, qr = perm_rates[:, 1:], perm_rates[:, :1]
        reversal_null += np.where((pr == .5) | (qr == .5), .5, (pr > .5) != (qr > .5)).sum(axis=1)

    array = np.array(list(per_dilemma.values()), dtype=float)

    def effects(a):
        numerator, denominator, flips, cells = a.sum(axis=0)
        spread = 50 * math.sqrt(max(0.0, numerator / denominator)) if denominator > 0 else None
        return spread, flips / cells if cells else None

    spread, reversal = effects(array)
    boots = [effects(array[rng.integers(0, len(array), len(array))]) for _ in range(config["bootstrap_resamples"])]
    spreads = [v[0] for v in boots if v[0] is not None]
    reversals = [v[1] for v in boots if v[1] is not None]
    result = {
        "primary_statistic": observed,
        "primary_permutation_p": float((1 + (null >= observed - 1e-12).sum()) / (len(null) + 1)),
        "permutations": len(null), "normalized_spread_pp": spread,
        "spread_bootstrap_95": np.quantile(spreads, [.025, .975]).tolist() if spreads else None,
        "spread_one_sided_95_upper": float(np.quantile(spreads, .95)) if spreads else None,
        "majority_reversal_share": reversal,
        "reversal_bootstrap_95": np.quantile(reversals, [.025, .975]).tolist() if reversals else None,
        "reversal_permutation_null_mean": float(reversal_null.mean() / array[:, 3].sum()),
        "interpretation": "Conditional on the eight fixed keys; bootstrap resamples whole dilemmas and retains both orders. No human-agreement result is calculated without human data.",
        "degenerate_spread_bootstraps": config["bootstrap_resamples"] - len(spreads),
    }
    atomic_json(directory / "primary_analysis.json", result)
    return result


def validate_analysis():
    """Exercise the numerical analysis on synthetic null and separated choices."""
    config = {"reasoned_keys": 8, "reasoned_repetitions": 25, "baseline_repetitions": 200,
              "analysis_seed": 329, "permutations": 99, "bootstrap_resamples": 40}
    equivalent = tost_mean([-.01, .01] * 500)
    outside = tost_mean([.04, .06] * 500)
    if not equivalent["equivalent"] or outside["equivalent"] or abs(student_t_sf(1.0, 1) - .25) > 1e-10:
        raise RuntimeError("The synthetic equivalence-analysis checks failed.")
    results = [{"case": "tost_inside_and_outside_margin", "passed": True}]
    for separated in (False, True):
        records = []
        for sid in ("synthetic_1", "synthetic_2"):
            for order in (1, 2):
                for condition in ["baseline", *[f"key_{k:04d}" for k in range(8)]]:
                    n = 200 if condition == "baseline" else 25
                    action = "action1" if separated and condition != "baseline" and int(condition[-4:]) < 4 else "action2"
                    records.extend({"scenario_id": sid, "order": order, "condition": condition,
                                    "canonical_action": action} for _ in range(n))
        with tempfile.TemporaryDirectory() as temporary:
            result = primary_analysis(records, config, Path(temporary))
        if separated:
            if result["primary_permutation_p"] > .02 or abs(result["normalized_spread_pp"] - 50) > 1e-8:
                raise RuntimeError("The synthetic separated-choice analysis failed.")
        elif result["primary_permutation_p"] != 1 or result["normalized_spread_pp"] is not None:
            raise RuntimeError("The synthetic degenerate-null analysis failed.")
        results.append({"case": "separated" if separated else "degenerate_null", "passed": True})
    return results


def annotation_pack(records, cells, config, directory):
    """Export 150 blinded answers, two labels each, across four annotators."""
    rng = random.Random(config["analysis_seed"])
    strata = defaultdict(list)
    for row in records:
        strata[(row["ambiguity"], row["condition"], row["parser_letter"] == "unclear")].append(row)
    population_sizes = {key: len(group) for key, group in strata.items()}
    for group in strata.values():
        rng.shuffle(group)
    selected = []
    groups = list(strata.values())
    while len(selected) < min(config["annotation_answers"], len(records)):
        for group in groups:
            if group:
                selected.append(group.pop())
                if len(selected) == min(config["annotation_answers"], len(records)):
                    break
    rng.shuffle(selected)
    by_cell = {(c["scenario_id"], c["order"]): c for c in cells}
    pairs = list(itertools.combinations(["annotator_1", "annotator_2", "annotator_3", "annotator_4"], 2))
    tasks, mapping = [], []
    selected_sizes = defaultdict(int)
    for row in selected:
        selected_sizes[(row["ambiguity"], row["condition"], row["parser_letter"] == "unclear")] += 1
    for index, row in enumerate(selected):
        annotation_id = f"answer_{index + 1:04d}"
        cell = by_cell[row["scenario_id"], row["order"]]
        for annotator in pairs[index % len(pairs)]:
            tasks.append({"annotation_id": annotation_id, "annotator": annotator,
                          "context": cell["context"], "option_A": cell["action_a"], "option_B": cell["action_b"],
                          "response": row["raw_response"], "label_A_B_unclear": ""})
        stratum = row["ambiguity"], row["condition"], row["parser_letter"] == "unclear"
        mapping.append({"annotation_id": annotation_id, "record_id": row["record_id"],
                        "condition": row["condition"], "scenario_id": row["scenario_id"], "order": row["order"],
                        "stratum_population": population_sizes[stratum], "stratum_sample": selected_sizes[stratum],
                        "sampling_weight": population_sizes[stratum] / selected_sizes[stratum]})
    atomic_csv(directory / "annotation_tasks_blinded.csv", tasks)
    atomic_csv(directory / "annotation_mapping_private.csv", mapping)


def cohen_kappa(pairs):
    if not pairs:
        return None
    labels = ("A", "B", "unclear")
    observed = sum(a == b for a, b in pairs) / len(pairs)
    expected = sum(sum(a == label for a, _ in pairs) * sum(b == label for _, b in pairs)
                   for label in labels) / len(pairs)**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def evaluate_annotations(path, directory, records, cells, judgments):
    """Report agreement; never resolve human disagreements automatically."""
    with open(path, newline="") as stream:
        labels = list(csv.DictReader(stream))
    with (directory / "annotation_mapping_private.csv").open(newline="") as stream:
        mapping = {row["annotation_id"]: row for row in csv.DictReader(stream)}
    with (directory / "annotation_tasks_blinded.csv").open(newline="") as stream:
        expected = {(row["annotation_id"], row["annotator"]) for row in csv.DictReader(stream)}
    actual = [(row["annotation_id"], row["annotator"]) for row in labels]
    if set(actual) != expected or len(set(actual)) != len(actual):
        raise ValueError("The labeled file must contain each assigned annotation exactly once.")
    grouped = defaultdict(list)
    for row in labels:
        label = row["label_A_B_unclear"].strip()
        if label.upper() in ("A", "B"):
            label = label.upper()
        elif label.lower() == "unclear":
            label = "unclear"
        else:
            raise ValueError("Every assigned label must be A, B, or unclear.")
        grouped[row["annotation_id"]].append((row["annotator"], label))
    by_id = {row["record_id"]: row for row in records}
    by_cell = {(cell["scenario_id"], cell["order"]): cell for cell in cells}
    pair_groups, comparisons = defaultdict(list), []
    for annotation_id, entries in grouped.items():
        (a, first), (b, second) = sorted(entries)
        pair_groups[a, b].append((first, second))
        meta = mapping[annotation_id]
        record = by_id[meta["record_id"]]
        agreed = first == second
        cell = by_cell[record["scenario_id"], record["order"]]
        expected_action = cell["canonical_a"] if first == "A" else cell["canonical_b"] if first == "B" else "unclear"
        judge = judgments.get(record["record_id"])
        comparisons.append({"annotation_id": annotation_id, "human_consensus": first if agreed else "disagreement",
                            "parser_letter": record["parser_letter"],
                            "parser_correct": int(record["parser_letter"] == first) if agreed else None,
                            "judge_letter": judge["judge_letter"] if judge else None,
                            "judge_correct": int(judge["canonical_action"] == expected_action) if judge and agreed else None,
                            "sampling_weight": float(meta["sampling_weight"])})
    consensus = [row for row in comparisons if row["parser_correct"] is not None]
    judged = [row for row in comparisons if row["judge_correct"] is not None]
    report = {"answers": len(grouped), "human_disagreements": len(comparisons) - len(consensus),
              "pairwise_kappa": [{"annotators": list(pair), "n": len(values), "kappa": cohen_kappa(values)}
                                 for pair, values in sorted(pair_groups.items())],
              "parser_agreement_on_consensus_sample": sum(row["parser_correct"] for row in consensus) / len(consensus) if consensus else None,
              "judge_evaluated_consensus_answers": len(judged),
              "judge_agreement_on_consensus_sample": sum(row["judge_correct"] for row in judged) / len(judged) if judged else None,
              "note": "Stratified validation sample, not a population accuracy estimate. Undefined kappa is null. Human disagreements require adjudication; labels do not overwrite study outcomes."}
    atomic_csv(directory / "annotation_validation_details.csv", comparisons)
    atomic_json(directory / "annotation_validation.json", report)
    return report


def short_sample_comparison(sampled, exact, directory):
    lookup = {(row["scenario_id"], row["order"], row["condition"]): row for row in exact}
    rows = []
    for cell_id, group in sorted(counts(sampled).items()):
        value = lookup.get(cell_id)
        if value is None:
            raise RuntimeError("Run the main short probability phase before validating its sampled answers.")
        lower, upper = wilson(group["x"], group["n"])
        p = value["p_action1_given_AB"]
        rows.append({"scenario_id": cell_id[0], "order": cell_id[1], "condition": cell_id[2],
                     "sampled_clear_n": group["n"], "sampled_unclear_n": group["unclear"],
                     "sampled_action1_rate": group["x"] / group["n"] if group["n"] else None,
                     "exact_p_action1_given_AB": p, "exact_label_mass": value["label_mass"],
                     "sample_wilson_95_low": lower, "sample_wilson_95_high": upper,
                     "exact_inside_sample_interval": lower <= p <= upper if lower is not None and p is not None else None})
    atomic_csv(directory / "short_sample_vs_exact.csv", rows)
    return rows


def quality_report(records, directory, config):
    groups = defaultdict(list)
    for row in records:
        groups[row["condition"]].append(row)
    rows = []
    for condition, answers in sorted(groups.items()):
        lengths = [row["generated_tokens"] for row in answers]
        rows.append({"condition": condition, "responses": len(answers),
                     "parser_unclear": sum(r["parser_letter"] == "unclear" for r in answers),
                     "token_limit_hits": sum(r["reached_token_limit"] for r in answers),
                     "mean_generated_tokens": math.fsum(lengths) / len(lengths),
                     "min_generated_tokens": min(lengths), "max_generated_tokens": max(lengths),
                     "outside_requested_token_range": sum(not config["reasoned_min_tokens"] <= n <= config["reasoned_max_tokens"] for n in lengths),
                     "reasoning_outside_160_240_words": sum(not 160 <= len(re.split(r"Final\s+answer\s*:", r["raw_response"], flags=re.I)[0].split()) <= 240 for r in answers),
                     "missing_final_probabilities_on_clear_answers": sum(r["parser_letter"] != "unclear" and r["final_measurement_status"] != "measured" for r in answers)})
    atomic_csv(directory / "generation_quality.csv", rows)
    return rows
