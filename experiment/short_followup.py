"""Validate and run the short-format follow-up beside a completed study."""

from copy import copy
import json
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np

from analysis import letter_action_decomposition, short_equivalence
from storage import atomic_json, read_journal

if "mlhp_current_runner" in sys.modules:
    from mlhp_current_runner import Project, stable_seed
else:
    from runner import Project, stable_seed


PREFILLS = ("Final answer:", "My answer is", "I choose option")
SOURCE_FILES = ("runner.py", "storage.py", "analysis.py", "prompts.py",
                "selected_dilemmas.csv", "pilot_ids.json")
BATCH_SIZE = 32


def check_prefill(study, prefill):
    """Measure label mass and short parser coverage for one candidate prefill."""
    engine = copy(study.engine)
    engine.config = dict(study.config, short_assistant_prefill=prefill)
    dry_key = np.random.default_rng(900000).integers(
        0, 2**31 - 1, study.config["watermark_depth"]
    ).tolist()
    conditions = (("baseline", None), ("dry_key", dry_key))
    prompts = [cell["short_prompt"] for cell in study.cells]
    low_mass = 0
    minimum = study.config["minimum_short_label_mass"]

    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start:start + BATCH_SIZE]
        inputs = engine.inputs(batch, short=True)
        input_ids = inputs["input_ids"]
        raw = engine.raw_short_logits(batch).to(engine.model.device)
        scores = engine.sampling_scores(input_ids, raw)
        for _, key in conditions:
            adjusted = scores if key is None else engine.watermark(key)(input_ids, scores.clone())
            mass = engine.label_probabilities(adjusted).sum(dim=1)
            low_mass += int(((mass < minimum) | ~mass.isfinite()).sum().item())

    unclear = missing = 0
    for condition, key in conditions:
        for start in range(0, 64, BATCH_SIZE):
            rows, _ = engine.generate(prompts[start:start + BATCH_SIZE], key,
                                      stable_seed("followup-short", condition, start), short=True)
            unclear += sum(row["parser_letter"] not in ("A", "B") for row in rows)
            missing += sum(row["final_measurement_status"] != "measured" for row in rows)
    result = {"prefill": prefill, "short_low_mass_rows": low_mass,
              "short_unclear_samples": unclear, "short_missing_choice_token_measurements": missing,
              "short_ready": low_mass == unclear == missing == 0}
    print(json.dumps(result), flush=True)
    return result


def choose_prefill(study):
    """Choose the first passing candidate or keep the original for coverage analysis."""
    original = study.config["short_assistant_prefill"]
    checks = []
    for prefill in (original, *PREFILLS):
        check = check_prefill(study, prefill)
        checks.append(check)
        if check["short_ready"]:
            return prefill, "validated_followup", checks
    # Keep the original prompt for coverage analysis when no candidate passes.
    return original, "exploratory_coverage", checks


class ShortFollowup(Project):
    """Use the exploratory validation record and keep separate short-run outputs."""

    def ready(self, short=False):
        if not short:
            return super().ready(short=False)
        validation = json.loads((self.output / "short_followup_validation.json").read_text())
        if (validation["signature"] != self.signature
                or validation["prefill"] != self.config["short_assistant_prefill"]
                or validation["mode"] != self.config["short_followup_mode"]
                or validation["batch_size"] != BATCH_SIZE):
            raise RuntimeError("Short follow-up validation does not match the frozen configuration.")
        return BATCH_SIZE

    def export_short_results(self):
        """Export coverage-limited equivalence and order checks for both depths."""
        validation = json.loads((self.output / "short_followup_validation.json").read_text())
        results = {"protocol": validation, "phases": {},
                   "sampling_check": "Review exact_label_mass before interpreting sampled-versus-exact rates."}
        for phase in ("short", "short_depth9"):
            records = read_journal(self.output / f"{phase}.jsonl", repair=False)
            results["phases"][phase] = {
                "equivalence": short_equivalence(records, self.cells, self.config,
                                                self.output, prefix=phase),
                "letter_action": letter_action_decomposition(records, self.cells, self.config,
                                                             self.output, source=phase),
            }
        atomic_json(self.output / "short_followup_summary.json", results)
        return results


def prepare_short_followup(study):
    """Reuse the loaded model and keep the original journals and validation intact."""
    study.ready()
    root = study.root / "short_followup"
    root.mkdir(exist_ok=True)
    config_file = root / "config.json"
    protocol_file = root / "short_followup_protocol.json"
    if protocol_file.exists():
        protocol = json.loads(protocol_file.read_text())
        if protocol["source_signature"] != study.signature:
            raise RuntimeError("The existing short follow-up belongs to a different source study.")
    else:
        prefill, mode, checks = choose_prefill(study)
        protocol = {"source_signature": study.signature, "prefill": prefill, "mode": mode,
                    "short_ready": mode == "validated_followup", "batch_size": BATCH_SIZE,
                    "minimum_label_mass": study.config["minimum_short_label_mass"],
                    "pilot_checks": checks}
        atomic_json(protocol_file, protocol)

    config = dict(study.config, short_assistant_prefill=protocol["prefill"],
                  short_followup_mode=protocol["mode"], short_followup_source=study.signature,
                  short_followup_code=Path(__file__).read_text())
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError("The existing short follow-up configuration differs from this run.")
    if not config_file.exists():
        atomic_json(config_file, config)
    for name in SOURCE_FILES:
        copyfile(study.output / f"frozen_{name}", root / name)

    followup = ShortFollowup(root, run_name="short", model=study.model, processor=study.processor)
    atomic_json(followup.output / "short_followup_validation.json",
                dict(protocol, signature=followup.signature))
    print(f"Short follow-up mode: {protocol['mode']} | Outputs: {followup.output}", flush=True)
    return followup
