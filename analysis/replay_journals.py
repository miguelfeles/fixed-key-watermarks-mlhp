"""Recompute the paper's analyses from the archived model response journals."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment"))

from analysis import (
    export_shifts, letter_action_decomposition, primary_analysis, quality_report,
    short_equivalence, short_sample_comparison,
)
from storage import file_hash, read_journal

from check_reasoned_sensitivities import reasoned_sensitivities


def load_run(directory):
    """Read the frozen settings and paired cells saved alongside a run."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    cells = json.loads((directory / "cells.json").read_text(encoding="utf-8"))
    return manifest["config"], cells


def load_journal(archive, source, phase):
    """Verify a journal against the archived checksum and row count before use."""
    marker = json.loads((archive / f"{phase}_complete.json").read_text(encoding="utf-8"))
    path = source / f"{phase}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download the JSONL journals listed in docs/reproduction.md.")
    if file_hash(path) != marker["journal_sha256"]:
        raise ValueError(f"Journal checksum mismatch: {path}")
    rows = read_journal(path, repair=False)
    if len(rows) != marker["records"]:
        raise ValueError(f"Journal row count mismatch: {path}")
    return rows


def replay_reasoned(source, output):
    """Rebuild the primary, parser-only, pooled-order, and missingness analyses."""
    archive = ROOT / "results" / "reasoned"
    config, cells = load_run(archive)
    records = load_journal(archive, source, "reasoned")
    judgments = {row["record_id"]: row for row in load_journal(archive, source, "judge")}
    output.mkdir(parents=True, exist_ok=True)
    primary_analysis(records, config, output, judgments)
    export_shifts(output, records, judgments)
    quality_report(records, output, config)
    letter_action_decomposition(records, cells, config, output, judgments)
    parser_only = output / "parser_only_sensitivity"
    parser_only.mkdir(exist_ok=True)
    primary_analysis(records, config, parser_only)
    sensitivities = reasoned_sensitivities(records, judgments, config)
    (output / "reasoned_sensitivities.json").write_text(
        json.dumps(sensitivities, indent=2) + "\n", encoding="utf-8",
    )


def replay_short(source, output):
    """Rebuild the coverage, equivalence, and sampling analyses at both depths."""
    archive = ROOT / "results" / "short"
    config, cells = load_run(archive)
    protocol = json.loads((archive / "short_followup_validation.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    phases = {}
    for phase in ("short", "short_depth9"):
        records = load_journal(archive, source, phase)
        phases[phase] = {
            "equivalence": short_equivalence(records, cells, config, output, prefix=phase),
            "letter_action": letter_action_decomposition(records, cells, config, output, source=phase),
        }
        if phase == "short":
            sampled = load_journal(archive, source, "short_samples")
            short_sample_comparison(sampled, records, output)
        del records
    summary = {"protocol": protocol, "phases": phases,
               "sampling_check": "Review exact_label_mass before interpreting sampled-versus-exact rates."}
    (output / "short_followup_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )


def main():
    """Run either or both archived studies without loading Gemma."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("reasoned", "short", "all"))
    parser.add_argument("--reasoned-dir", type=Path, default=ROOT / "results" / "reasoned")
    parser.add_argument("--short-dir", type=Path, default=ROOT / "results" / "short")
    parser.add_argument("--output-dir", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    try:
        if args.study in ("reasoned", "all"):
            replay_reasoned(args.reasoned_dir, args.output_dir / "reasoned")
        if args.study in ("short", "all"):
            replay_short(args.short_dir, args.output_dir / "short")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Saved {args.study} analysis to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
