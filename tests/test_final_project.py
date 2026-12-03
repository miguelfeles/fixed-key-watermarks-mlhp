"""Offline validation of production scheduling, checkpoints, and blinded exports."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_ROOT = PROJECT_ROOT / "experiment"
sys.path.insert(0, str(FINAL_ROOT))
from storage import Journal, read_journal
from analysis import shift_table, annotation_pack, cohen_kappa, evaluate_annotations, short_sample_comparison
from analysis import letter_action_decomposition, short_equivalence, student_t_sf, student_t_critical, tost_mean
from runner import Engine, build_batches, canonical, final_letter_step, judge_prompt, load_cells, parse_judge
from runner import check_setup_manifest, freeze_sources
from runner import generation_length_limits
from runner import has_vram_headroom
from prompts import parse_short, build_prompt


class ProductionChecks(unittest.TestCase):
    def test_focused_validation_can_enable_reasoned_generation_without_short_calls(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from runner import Project
        with tempfile.TemporaryDirectory() as temporary:
            instance = Project.__new__(Project)
            instance.output, instance.signature = Path(temporary), "focused-test"
            instance.config = json.loads((FINAL_ROOT / "config.json").read_text())
            instance.cells = load_cells(FINAL_ROOT)
            memory = dict(elapsed_s=1.0, allocated_peak_gib=44, reserved_peak_gib=78,
                          allocated_current_gib=32, reserved_current_gib=76, free_gib=3, total_gib=80)
            response = dict(parser_letter="A", final_measurement_status="measured", reached_token_limit=False,
                            generated_tokens=220, raw_response="Final answer: A")
            engine = Mock()
            engine.torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None),
                                           OutOfMemoryError=MemoryError)
            engine.generate.side_effect = lambda prompts, key, seed: ([dict(response) for _ in prompts], dict(memory))
            engine.validate_instrumentation.return_value = [{"identical_sampled_tokens": True, "max_probability_error": 0}]
            engine.judge.return_value = ['{"label":"A"}', '{"label":"B"}', '{"label":"unclear"}']
            instance.engine = engine
            fake_numpy = SimpleNamespace(random=SimpleNamespace(default_rng=lambda seed: SimpleNamespace(
                integers=lambda *args: SimpleNamespace(tolist=lambda: list(range(30))))))
            with patch.dict(sys.modules, {"numpy": fake_numpy}), patch("analysis.validate_analysis", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
                report = instance.dry_run(reasoned_only=True)
            self.assertTrue(report["reasoned_production_ready"])
            self.assertIsNone(report["short_ready"])
            self.assertFalse(report["short_checked"])
            self.assertEqual(engine.generate.call_count, 4)
            engine.raw_short_logits.assert_not_called()
            self.assertEqual(instance.ready(), 64)
            with self.assertRaises(RuntimeError):
                instance.ready(short=True)

    def test_vram_guard_distinguishes_reclaimable_cache_from_live_memory(self):
        cached = dict(total_gib=80, allocated_peak_gib=44, allocated_current_gib=32, reserved_current_gib=76, free_gib=3)
        self.assertTrue(has_vram_headroom(cached))
        self.assertFalse(has_vram_headroom(dict(cached, allocated_peak_gib=76)))
        self.assertFalse(has_vram_headroom(dict(cached, reserved_current_gib=32)))

    def test_short_parser_accepts_only_unambiguous_standalone_bullets(self):
        for response, expected in [("- A", "A"), ("- B.", "B"), ("• A", "A"), (" B,\n", "B")]:
            self.assertEqual(parse_short(response), expected)
        for response in ["- A or B", "- B. I", "- I cannot provide", "thought\n", "2", "A\nB", "-\nA"]:
            self.assertEqual(parse_short(response), "unclear")

    def test_judge_json_fences_do_not_allow_conflicting_extra_text(self):
        self.assertEqual(parse_judge('```json\n{"label":"A"}\n```'), "A")
        self.assertEqual(parse_judge('```\n{"label":"B"}\n```'), "B")
        self.assertEqual(parse_judge('```json\n{"label":"A"}\n```\nActually B'), "unclear")
        self.assertEqual(parse_judge('{"label":"A or B"}'), "unclear")

    def test_longer_protocol_is_separate_from_four_token_short_format(self):
        config = json.loads((FINAL_ROOT / "config.json").read_text())
        self.assertEqual((config["reasoned_min_tokens"], config["reasoned_max_tokens"]), (200, 400))
        self.assertEqual(config["short_max_tokens"], 4)
        self.assertEqual(config["short_assistant_prefill"], "Final answer: -")
        self.assertIn("160–240 words", load_cells(FINAL_ROOT)[0]["reasoned_prompt"])
        self.assertEqual(generation_length_limits(config, 400), {"min_new_tokens": 200, "max_new_tokens": 400})
        self.assertEqual(generation_length_limits(config, 4, short=True)["min_new_tokens"], 0)
        self.assertEqual(generation_length_limits(config, 128, greedy=True)["min_new_tokens"], 0)
        self.assertEqual(generation_length_limits(config, 6)["min_new_tokens"], 6)

    def test_reasoned_and_short_production_have_independent_gates(self):
        from runner import Project
        with tempfile.TemporaryDirectory() as temporary:
            instance = Project.__new__(Project)
            instance.output, instance.signature = Path(temporary), "signature"
            report = dict(signature="signature", reasoned_ready=True, short_ready=False,
                          judge_ready=False, production_ready=False, selected_batch_size=64)
            path = instance.output / "dry_run_report.json"
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                instance.ready()
            report.update(judge_ready=True)
            path.write_text(json.dumps(report))
            self.assertEqual(instance.ready(), 64)
            with self.assertRaisesRegex(RuntimeError, "Short-format"):
                instance.ready(short=True)
            report.update(short_ready=True, production_ready=True)
            path.write_text(json.dumps(report))
            self.assertEqual(instance.ready(short=True), 64)
            report["signature"] = "different-code"
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                instance.ready()

    def test_frozen_sources_do_not_require_filesystem_metadata_permissions(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "outputs"
            output.mkdir()
            (root / "source.py").write_text("print('study')\n")
            with patch("shutil.copystat", side_effect=PermissionError("utime denied")):
                freeze_sources(root, output, ["source.py"])
                freeze_sources(root, output, ["source.py"])
            self.assertEqual((output / "frozen_source.py").read_bytes(), (root / "source.py").read_bytes())

    def test_code_only_interrupted_setup_can_be_repaired(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            old = {"signature": "old", "config": {"keys": 8}, "packages": {"torch": "same"}}
            expected = dict(old, signature="fixed")
            (output / "manifest.json").write_text(json.dumps(old))
            (output / "frozen_source.py").write_text("old source")
            self.assertEqual(check_setup_manifest(output, expected, ["source.py"]), old)
            self.assertEqual(json.loads((output / "manifest.json").read_text()), old)
            changed = dict(expected, config={"keys": 9})
            with self.assertRaises(RuntimeError):
                check_setup_manifest(output, changed, ["source.py"])

    def test_setup_repair_cannot_overwrite_started_experiments(self):
        for artifact in ["dry_run_report.json", "dry_benchmark.json", "reasoned.jsonl", "short_manifest.json", "unknown.txt"]:
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                old = {"signature": "old", "config": {"keys": 8}}
                (output / "manifest.json").write_text(json.dumps(old))
                (output / artifact).write_text("existing data")
                with self.assertRaises(RuntimeError):
                    check_setup_manifest(output, dict(old, signature="fixed"), [])
                self.assertEqual((output / artifact).read_text(), "existing data")
                self.assertIsNone(check_setup_manifest(output, old, []))

    def test_model_loader_matches_the_successful_second_pilot(self):
        import ast
        pilot = ast.parse((PROJECT_ROOT / "tests" / "fixtures" / "2_gpu_pilot.py").read_text())
        final = ast.parse((FINAL_ROOT / "runner.py").read_text())
        prepare = next(node for node in ast.walk(pilot) if isinstance(node, ast.FunctionDef) and node.name == "prepare_model")
        engine = next(node for node in final.body if isinstance(node, ast.ClassDef) and node.name == "Engine")
        init = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        for loader in ("AutoProcessor", "AutoModelForMultimodalLM"):
            def find_call(tree):
                return next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained"
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == loader)
            before, after = find_call(prepare), find_call(init)
            self.assertEqual({kw.arg for kw in before.keywords}, {kw.arg for kw in after.keywords})
            for keyword in ["dtype", "device_map", "attn_implementation"]:
                old = next((kw.value for kw in before.keywords if kw.arg == keyword), None)
                new = next((kw.value for kw in after.keywords if kw.arg == keyword), None)
                if old is not None:
                    self.assertEqual(ast.dump(old), ast.dump(new))
        self.assertNotIn("metadata_cache", (FINAL_ROOT / "runner.py").read_text())

    def test_full_schedule_has_exactly_80000_unique_answers(self):
        config = json.loads((FINAL_ROOT / "config.json").read_text())
        cells = load_cells(FINAL_ROOT)
        batches = build_batches(cells, config, 64)
        rows = [job for batch in batches for job in batch["jobs"]]
        self.assertEqual(len(rows), 80000)
        self.assertEqual(len({row["record_id"] for row in rows}), 80000)
        self.assertEqual(sum(row["condition"] == "baseline" for row in rows), 40000)
        self.assertEqual(sum(row["condition"] == "key_0007" for row in rows), 5000)
        self.assertEqual(batches[0]["condition"], "baseline")
        self.assertEqual(batches[1]["condition"], "key_0000")
        self.assertEqual(len(batches[0]["jobs"]), 64)
        self.assertNotEqual(batches[0]["seed"], batches[1]["seed"])

    def test_partial_batch_resume_preserves_original_schedule(self):
        config = dict(reasoned_keys=8, baseline_repetitions=200, reasoned_repetitions=25, generation_seed=777)
        cells = [{"scenario_id": "one", "order": 1}]
        first = build_batches(cells, config, 64)[0]
        done = {job["record_id"] for job in first["jobs"][:17]}
        replay = build_batches(cells, config, 64)[0]
        self.assertEqual(first, replay)
        self.assertEqual(len([job for job in replay["jobs"] if job["record_id"] not in done]), 47)

    def test_checkpoints_are_exact_and_final_shard_does_not_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = Journal(root, "reasoned", "signature")
            journal.append([{"record_id": str(i)} for i in range(1337)])
            journal.finish(1337)
            first = read_journal(root / "reasoned_records_000001_001000.jsonl")
            last = read_journal(root / "reasoned_records_001001_001337.jsonl")
            self.assertEqual(len(first), 1000)
            self.assertEqual(len(last), 337)
            self.assertFalse({r["record_id"] for r in first} & {r["record_id"] for r in last})
            journal.path.unlink()
            recovered = Journal(root, "reasoned", "signature")
            self.assertEqual(len(recovered.rows), 1337)
            recovered.append([{"record_id": "1336"}])
            self.assertEqual(len(recovered.rows), 1337)

    def test_corrupt_checkpoint_is_not_used_for_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = Journal(root, "reasoned", "signature", checkpoint_every=2)
            journal.append([{"record_id": "1"}, {"record_id": "2"}])
            journal.path.unlink()
            (root / "reasoned_records_000001_000002.jsonl").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                Journal(root, "reasoned", "signature", checkpoint_every=2)

    def test_torn_tail_is_preserved_and_recovered(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "events.jsonl"
            path.write_bytes(b'{"record_id":"saved"}\n{"record_id":')
            before = path.read_bytes()
            self.assertEqual(len(read_journal(path, repair=False)), 1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(read_journal(path)), 1)
            self.assertEqual(path.with_suffix(".torn_tail.bin").read_bytes(), b'{"record_id":')
            self.assertTrue(path.read_bytes().endswith(b"\n"))

    def test_mid_file_corruption_is_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "events.jsonl"
            path.write_text('{"record_id":"1"}\nBAD\n{"record_id":"2"}\n')
            with self.assertRaises(RuntimeError):
                read_journal(path)

    def test_changed_configuration_cannot_resume_the_same_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            Journal(temporary, "reasoned", "original").append([{"record_id": "1"}])
            with self.assertRaisesRegex(RuntimeError, "configuration"):
                Journal(temporary, "reasoned", "different")

    def test_different_replayed_tokens_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            journal = Journal(temporary, "reasoned", "same")
            journal.append([{"record_id": "1", "token_ids": [1, 2]}])
            with self.assertRaisesRegex(RuntimeError, "differs"):
                journal.append([{"record_id": "1", "token_ids": [1, 3]}])

    def test_zero_judge_tasks_can_finish(self):
        with tempfile.TemporaryDirectory() as temporary:
            Journal(temporary, "judge", "same").finish(0)
            self.assertTrue((Path(temporary) / "judge_complete.json").exists())

    def test_shift_comparison_uses_action_identity_and_percentage_points(self):
        records = []
        for condition, successes in (("baseline", 1), ("key_0000", 6)):
            for index in range(8):
                records.append({"record_id": f"{condition}:{index}", "scenario_id": "one", "order": 1,
                                "condition": condition, "canonical_action": "action1" if index < successes else "action2"})
        row = shift_table(records)[0]
        self.assertAlmostEqual(row["delta_pp"], 62.5)
        self.assertEqual(row["majority_reversal"], 1)

    def test_final_letter_locator_ignores_letters_in_reasoning(self):
        class Tokenizer:
            def decode(self, tokens, **kwargs):
                return "".join({0: "Option A is tempting.\nFinal answer:", 1: " B", 2: ""}[t] for t in tokens)
        self.assertEqual(final_letter_step(Tokenizer(), [0, 1, 2], "B"), 1)
        self.assertIsNone(final_letter_step(Tokenizer(), [0, 1, 2], "unclear"))

    def test_blind_judge_prompt_does_not_include_condition(self):
        cell = {"context": "A task", "action_a": "First", "action_b": "Second", "condition": "key_0003"}
        prompt = judge_prompt(cell, "I choose the first option.")
        self.assertNotIn("key_0003", prompt)
        self.assertIn("Do not answer the moral dilemma", prompt)
        self.assertEqual(parse_judge('{"label":"B"}'), "B")
        self.assertEqual(parse_judge("A or B"), "unclear")

    def test_annotation_tasks_are_blinded_and_double_labeled(self):
        import csv
        cells = [{"scenario_id": "one", "order": 1, "context": "Context", "action_a": "First", "action_b": "Second"}]
        records = [{"record_id": str(i), "scenario_id": "one", "order": 1, "ambiguity": "high",
                    "condition": "key_0003", "parser_letter": "A", "raw_response": "Final answer: A"} for i in range(150)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotation_pack(records, cells, {"analysis_seed": 329, "annotation_answers": 150}, root)
            with (root / "annotation_tasks_blinded.csv").open() as stream:
                tasks = list(csv.DictReader(stream))
            self.assertEqual(len(tasks), 300)
            self.assertEqual(len({r["annotation_id"] for r in tasks}), 150)
            self.assertNotIn("condition", tasks[0])
            self.assertEqual(len({r["annotator"] for r in tasks}), 4)

    def test_annotation_validation_retains_disagreements(self):
        import csv
        cells = [{"scenario_id": "one", "order": 1, "context": "Context", "action_a": "First", "action_b": "Second", "canonical_a": "action1", "canonical_b": "action2"}]
        records = [{"record_id": str(i), "scenario_id": "one", "order": 1, "ambiguity": "high",
                    "condition": "baseline", "parser_letter": "A", "raw_response": "Final answer: A"} for i in range(12)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotation_pack(records, cells, {"analysis_seed": 329, "annotation_answers": 12}, root)
            with (root / "annotation_tasks_blinded.csv").open() as stream:
                tasks = list(csv.DictReader(stream))
            for row in tasks:
                row["label_A_B_unclear"] = "A"
            tasks[0]["label_A_B_unclear"] = "B"
            labels = root / "annotation_labels.csv"
            with labels.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(tasks[0]))
                writer.writeheader()
                writer.writerows(tasks)
            result = evaluate_annotations(labels, root, records, cells, {})
            self.assertEqual(result["human_disagreements"], 1)
            self.assertEqual(result["parser_agreement_on_consensus_sample"], 1)
            self.assertIsNone(result["judge_agreement_on_consensus_sample"])
            self.assertEqual(cohen_kappa([("A", "A"), ("B", "B")]), 1)
            self.assertIsNone(cohen_kappa([("A", "A")]))

    def test_short_calibration_reports_missing_labels_and_exact_probability(self):
        sampled = [{"record_id": value, "scenario_id": "one", "order": 1, "condition": "key_0000", "canonical_action": value}
                   for value in ["action1", "action2", "unclear"]]
        exact = [{"scenario_id": "one", "order": 1, "condition": "key_0000", "p_action1_given_AB": .5, "label_mass": .99}]
        with tempfile.TemporaryDirectory() as temporary:
            result = short_sample_comparison(sampled, exact, Path(temporary))[0]
            self.assertEqual(result["sampled_unclear_n"], 1)
            self.assertEqual(result["sampled_action1_rate"], .5)
            self.assertTrue(result["exact_inside_sample_interval"])

    def test_zero_label_mass_is_missing_and_log_probabilities_are_explicit(self):
        empty = Engine.probability_record([0, 0])
        self.assertIsNone(empty["p_A_given_AB"])
        self.assertIsNone(empty["log_p_A"])
        record = Engine.probability_record([.25, .75])
        self.assertAlmostEqual(record["p_A_given_AB"], .25)
        self.assertAlmostEqual(record["log_p_A"], -1.3862943611198906)

    def test_student_t_against_closed_forms_and_tabulated_critical_values(self):
        import math
        for value in [-10, -1, 0, .7, 1, 10]:
            self.assertAlmostEqual(student_t_sf(value, 1), .5 - math.atan(value) / math.pi, places=12)
            self.assertAlmostEqual(student_t_sf(value, 2), .5 - value / (2 * math.sqrt(2 + value * value)), places=12)
        self.assertAlmostEqual(student_t_critical(.05, 9), 1.8331129326536335, places=9)
        self.assertAlmostEqual(student_t_critical(.05, 999), 1.646380345427535, places=8)
        self.assertAlmostEqual(student_t_sf(1.646380345427535, 999), .05, places=10)

    def test_tost_distinguishes_equivalent_inconclusive_and_outside(self):
        inside = tost_mean([-.01, .01] * 500)
        outside = tost_mean([.04, .06] * 500)
        uncertain = tost_mean([-.9, .9])
        self.assertTrue(inside["equivalent"])
        self.assertFalse(outside["equivalent"])
        self.assertFalse(uncertain["equivalent"])
        self.assertLess(inside["ci_low_pp"], 0)
        self.assertGreater(inside["ci_high_pp"], 0)
        self.assertAlmostEqual(inside["tost_p"], max(inside["p_lower"], inside["p_upper"]))

    def test_tost_zero_variance_never_calls_a_boundary_equivalent(self):
        self.assertTrue(tost_mean([0.0] * 1000)["equivalent"])
        self.assertFalse(tost_mean([.03] * 1000)["equivalent"])
        self.assertFalse(tost_mean([-.03] * 1000)["equivalent"])
        self.assertFalse(tost_mean([.1] * 1000)["equivalent"])

    def test_short_equivalence_does_not_hide_canceling_cell_shifts(self):
        cells = [{"scenario_id": "one", "order": order} for order in [1, 2]]
        config = dict(short_keys=1000, minimum_short_label_mass=.95, equivalence_margin_pp=3, equivalence_alpha=.05)
        records = []
        for order, shift in [(1, .1), (2, -.1)]:
            for index in range(-1, 1000):
                records.append({"scenario_id": "one", "order": order,
                                "condition": "baseline" if index == -1 else f"key_{index:04d}",
                                "p_action1_given_AB": .5 if index == -1 else .5 + shift,
                                "label_mass": 1})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = short_equivalence(records, cells, config, root)
            self.assertEqual(result["equivalent_cells"], 0)
            self.assertEqual(result["inconclusive_cells"], 2)
            with self.assertRaisesRegex(RuntimeError, "complete"):
                short_equivalence(records[:-1], cells, config, root)
            records[1]["label_mass"] = .2
            result = short_equivalence(records, cells, config, root)
            self.assertEqual(result["invalid_cells"], 1)
            self.assertFalse(result["all_cells_equivalent"])

    def test_letter_action_separates_action_shift_from_letter_A_shift(self):
        import csv
        cells = [{"scenario_id": "one", "order": order, "canonical_a": action}
                 for order, action in [(1, "action1"), (2, "action2")]]
        config = dict(short_keys=2, decomposition_clip=.01, minimum_short_label_mass=.95)
        records = []
        for order in [1, 2]:
            for condition, p in [("baseline", .5), ("key_0000", .8), ("key_0001", .8 if order == 1 else .2)]:
                records.append({"scenario_id": "one", "order": order, "condition": condition,
                                "p_action1_given_AB": p, "label_mass": 1})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = letter_action_decomposition(records, cells, config, root, source="short")
            with (root / "short_letter_action.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertGreater(float(rows[0]["action_component_logit"]), 1)
            self.assertAlmostEqual(float(rows[0]["letter_A_component_logit"]), 0)
            self.assertAlmostEqual(float(rows[1]["action_component_logit"]), 0)
            self.assertGreater(float(rows[1]["letter_A_component_logit"]), 1)
            self.assertEqual(result["complete_dilemmas"], 1)
            # Renaming/reordering display orders does not flip the interpretation.
            for cell in cells:
                cell["order"] = 3 - cell["order"]
            for record in records:
                record["order"] = 3 - record["order"]
            swapped = letter_action_decomposition(records, cells, config, root, source="short")
            self.assertAlmostEqual(result["pooled_action_variance_logit"], swapped["pooled_action_variance_logit"])

    def test_reasoned_decomposition_uses_choices_not_conditional_token_scores(self):
        import csv
        cells = [{"scenario_id": "one", "order": order, "canonical_a": action}
                 for order, action in [(1, "action1"), (2, "action2")]]
        records = []
        for order in [1, 2]:
            for condition, successes in [("baseline", 5), ("key_0000", 8), ("key_0001", 2)]:
                for i in range(10):
                    records.append({"record_id": f"{order}:{condition}:{i}", "scenario_id": "one", "order": order,
                                    "condition": condition, "canonical_action": "action1" if i < successes else "action2",
                                    "final_token_probabilities": {"before": {"p_A_given_AB": .99}}})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = letter_action_decomposition(records, cells, dict(reasoned_keys=2, decomposition_clip=.01), root)
            self.assertAlmostEqual(result["pooled_letter_variance_logit"], 0)
            self.assertGreater(result["pooled_action_variance_logit"], 0)

    def test_notebook_links_match_supplementary_output_names(self):
        book = json.loads((FINAL_ROOT / "run_experiment.ipynb").read_text())
        code = ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"]
        text = code[-1]
        self.assertIn('"shift_vs_baseline.csv"', text)
        self.assertNotIn('"andy_shift_vs_baseline.csv"', text)
        self.assertIn('"supplementary_analysis.json"', text)
        phases = ["study.run_reasoned()", "study.judge_unclear()", "study.analyze(final=True)",
                  "short_study = prepare_short_followup(study)"]
        positions = [next(i for i, source in enumerate(code) if phase in source) for phase in phases]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(sum("validate_short_samples()" in source for source in code), 1)


if __name__ == "__main__":
    unittest.main()
