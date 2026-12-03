"""Second technical pilot: watermark checks, batching, and repeated choices."""

from __future__ import annotations

import csv
import math
import fcntl
from collections import defaultdict
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from gpu_pilot import MODEL_ID, SETTINGS, append_record, check_environment, export_csv, load_records
from study_utils import build_prompt, load_dilemma, make_orders, parse_reasoned


def load_cells(root):
    """Accept separate uploads or the existing data/ folder, without changing inputs."""
    def find(name):
        candidates = [p for p in (root / "data" / name, root / name) if p.is_file()]
        if len(candidates) == 2 and candidates[0].read_bytes() != candidates[1].read_bytes():
            raise ValueError(f"Two different copies of {name} were found. Keep only the intended input.")
        for path in (root / "data" / name, root / name):
            if path.is_file():
                return path
        raise FileNotFoundError(f"Upload {name} beside the Python files or inside data/.")

    data_path, ids_path = find("selected_dilemmas.csv"), find("pilot_ids.json")
    with data_path.open() as stream:
        selected = list(csv.DictReader(stream))
    index = {r["scenario_id"]: r for r in selected}
    ids = json.loads(ids_path.read_text())["pilot_ids"]
    if len(selected) != 100 or len(index) != 100 or len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected 100 unique selected dilemmas and 10 unique pilot IDs.")
    if not set(ids).issubset(index):
        raise ValueError("Some pilot IDs are missing from the selected data.")
    if sum(index[sid]["ambiguity"] == "high" for sid in ids) != 5:
        raise ValueError("Expected five high-ambiguity pilot dilemmas.")
    if sum(index[sid]["ambiguity"] == "low" for sid in ids) != 5:
        raise ValueError("Expected five low-ambiguity pilot dilemmas.")
    cells = []
    for sid in ids:
        dilemma = load_dilemma(index[sid])
        for order in make_orders(dilemma):
            cells.append({
                "scenario_id": sid, "ambiguity": dilemma.ambiguity,
                "generation_rule": dilemma.generation_rule, "order": order.order,
                "canonical_a": order.canonical_a, "canonical_b": order.canonical_b,
                "action_a": order.action_a, "action_b": order.action_b,
                "reasoned_prompt": build_prompt(order, "reasoned"),
                "short_prompt": build_prompt(order, "short"),
            })
    return cells, (data_path, ids_path)

def make_jobs(cells, repeats):
    return [dict(cell, repetition=repetition) for cell in cells for repetition in range(repeats)]

def identity(row):
    return row["scenario_id"], row["order"], row["condition"], row["repetition"]

def canonical_action(letter, cell):
    if letter == "A":
        return cell["canonical_a"]
    if letter == "B":
        return cell["canonical_b"]
    return "unclear"

def wilson_interval(successes, n):
    """Descriptive 95% binomial interval; zero observed events is not zero risk."""
    if n == 0:
        return None, None
    z = 1.959963984540054
    rate = successes / n
    denominator = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)

def summarize_choices(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["scenario_id"], row["order"], row["condition"])].append(row)
    summary = []
    for (sid, order, condition), rows in sorted(groups.items()):
        valid = [r for r in rows if r["canonical_action"] != "unclear"]
        successes = sum(r["canonical_action"] == "action1" for r in valid)
        low, high = wilson_interval(successes, len(valid))
        summary.append({
            "scenario_id": sid, "order": order, "condition": condition,
            "responses": len(rows), "clear_responses": len(valid),
            "unclear_responses": len(rows) - len(valid),
            "action1_count": successes,
            "action1_rate_given_clear": successes / len(valid) if valid else None,
            "wilson_low": low, "wilson_high": high,
            "token_limit_hits": sum(r["reached_token_limit"] for r in rows),
        })
    return summary

def trim_at_eos(tokens, eos_ids):
    """Remove padding after the first EOS while retaining the EOS token itself."""
    eos = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    for position, token in enumerate(tokens):
        if token in eos:
            return tokens[:position + 1]
    return tokens

def choose_batch_size(benchmarks):
    """Choose by speed and technical completion, never by observed key effects."""
    candidates = []
    for size in sorted({r["batch_size"] for r in benchmarks}):
        rows = [r for r in benchmarks if r["batch_size"] == size]
        if len(rows) != 4 or any(r["status"] != "ok" for r in rows):
            continue
        seconds = sum(r["elapsed_s"] for r in rows)
        candidates.append((sum(r["responses"] for r in rows) / seconds, size))
    if not candidates:
        raise RuntimeError("No batch size completed both baseline and watermark benchmark trials.")
    return max(candidates)[1]

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "2_gpu_pilot"
REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
PLAN = {
    "model_revision": REVISION, "keys": 4, "repeats_per_cell": 8,
    "exploratory_key_seed": 42000, "sampling_seed": 20261128,
    "batch_sizes": [1, 4, 8, 16], "benchmark_trials": 2,
    "temperature": SETTINGS["temperature"], "top_k": SETTINGS["top_k"],
    "top_p": SETTINGS["top_p"], "max_new_tokens": 220, "depth": 30,
}



def model_provenance(model):
    """Do not claim a fixed revision for an existing model that cannot be verified."""
    config = model.config
    name = str(getattr(config, "_name_or_path", ""))
    if MODEL_ID.lower() not in name.lower():
        raise RuntimeError(f"The existing model is {name!r}, not {MODEL_ID}. Do not mix models across pilots.")
    reported = getattr(model, "_mlhp_model_revision", None) or getattr(config, "_commit_hash", None)
    if reported and reported != REVISION:
        raise RuntimeError("The existing model uses a different revision from pilot 1.")
    return {"name_or_path": name, "reported_revision": reported, "revision_verified": reported == REVISION}


def prepare_model(model=None, processor=None):
    """Reuse notebook objects, or load one model into the kernel if none remain."""
    if (model is None) != (processor is None):
        raise RuntimeError("Pass both model and processor from the notebook, or neither. A partial pair will not trigger a second model load.")
    if model is not None:
        provenance = model_provenance(model)
        if str(model.device).split(":")[0] != "cuda":
            raise RuntimeError("The existing model is not on the CUDA GPU.")
        if not hasattr(processor, "apply_chat_template") or not hasattr(processor, "tokenizer"):
            raise RuntimeError("Pass the original AutoProcessor together with the model.")
        print("Reusing the model and processor already in notebook memory.", flush=True)
        if not provenance["revision_verified"]:
            print("The existing model's revision is unavailable; recording it as unverified rather than assuming a commit.", flush=True)
        return model.eval(), processor

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    check_environment()
    print("No resident model was found. Loading the cached weights once into this notebook kernel.", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa",
    ).eval()
    model._mlhp_model_revision = REVISION
    return model, processor


def save_json(name, value):
    path = OUTPUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def run(model=None, processor=None):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor, GenerationConfig
    from transformers import SynthIDTextWatermarkingConfig, set_seed
    from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper

    cells, paths = load_cells(ROOT)
    model, processor = prepare_model(model, processor)
    provenance = model_provenance(model)
    environment = check_environment()
    if transformers.__version__ != "5.24.1":
        raise RuntimeError("Use transformers==5.24.1, matching the completed first pilot.")
    packages = {n: importlib.metadata.version(n) for n in ("torch", "transformers", "numpy", "accelerate", "huggingface_hub")}
    digest = hashlib.sha256(json.dumps({"plan": PLAN, "model_provenance": provenance}, sort_keys=True).encode())
    for path in [ROOT / n for n in ("2_gpu_pilot.py", "gpu_pilot.py", "study_utils.py")] + list(paths):
        digest.update(path.read_bytes())
    run_hash = digest.hexdigest()
    manifest_path = OUTPUT / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if old and (old["fingerprint"] != run_hash or old["packages"] != packages):
        raise RuntimeError("Code, data, settings, or packages changed. Use a new output folder rather than mixing runs.")

    keys = {
        f"key_{k}": np.random.default_rng(PLAN["exploratory_key_seed"] + k).integers(0, 2**31 - 1, PLAN["depth"]).tolist()
        for k in range(PLAN["keys"])
    }
    conditions = ["no_watermark", *keys]
    save_json("manifest.json", {
        "fingerprint": run_hash, "packages": packages, "plan": PLAN,
        "model_id": MODEL_ID, "requested_revision": REVISION,
        "model_revision": REVISION if provenance["revision_verified"] else None, "model_provenance": provenance,
        "subkeys": keys, "environment": environment,
        "started_at": old["started_at"] if old else datetime.now(timezone.utc).isoformat(),
        "note": "Exploratory only. No key or dilemma will be selected for a confirmatory run based on these effects.",
    })

    def processor_for(condition, device):
        return SynthIDTextWatermarkLogitsProcessor(
            ngram_len=SETTINGS["ngram_len"], keys=keys[condition],
            sampling_table_size=SETTINGS["sampling_table_size"],
            sampling_table_seed=SETTINGS["sampling_table_seed"],
            context_history_size=SETTINGS["context_history_size"],
            device=device, skip_first_ngram_calls=False,
        )

    # Check state isolation without involving model numerics or sampled text.
    print("1/4 Checking SynthID state, reset behavior, and batch row isolation...", flush=True)
    device = torch.device("cuda:0")
    histories = torch.tensor([[0, 0, 11, 12, 13, 14], [21, 22, 11, 12, 13, 14], [31, 32, 33, 34, 35, 36]], device=device)
    batched = processor_for("key_0", device)
    singles = [processor_for("key_0", device) for _ in range(3)]
    max_error = 0.0
    reset_error = 0.0
    changed = False
    for step in range(8):
        logits = torch.linspace(-1, 1, 512, device=device).repeat(3, 1)
        result = batched(histories, logits.clone())
        separate = torch.cat([p(histories[i:i+1], logits[i:i+1].clone()) for i, p in enumerate(singles)])
        probs, separate_probs = result.softmax(-1), separate.softmax(-1)
        max_error = max(max_error, float((probs - separate_probs).abs().max()))
        changed |= bool((probs - logits.softmax(-1)).abs().max() > 1e-6)
        if step == 0:
            fresh = processor_for("key_0", device)(histories, logits.clone()).softmax(-1)
            reset_error = float((probs - fresh).abs().max())
        histories = torch.cat([histories, torch.tensor([[41 + step], [51 + step], [61 + step]], device=device)], dim=1)
    checks = {"batch_vs_separate_max_probability_error": max_error, "fresh_reset_max_probability_error": reset_error, "synthetic_distribution_changed": changed}
    save_json("watermark_checks.json", checks)
    if max_error > 1e-6 or reset_error > 1e-6 or not changed:
        raise RuntimeError("SynthID technical checks failed. Do not continue to batched generation.")
    (OUTPUT / "synthid_processor_source.py").write_text(inspect.getsource(SynthIDTextWatermarkLogitsProcessor))
    del batched, singles, histories, result, separate, logits, probs, separate_probs, fresh

    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(prompts):
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        return processor.apply_chat_template(
            conversations, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False, padding=True,
        ).to(model.device)

    def generate(prompts, condition, seed, max_tokens=220, scores=False):
        inputs = tokenize(prompts)
        watermark = None if condition == "no_watermark" else SynthIDTextWatermarkingConfig(
            keys=keys[condition], ngram_len=SETTINGS["ngram_len"],
            sampling_table_size=SETTINGS["sampling_table_size"], sampling_table_seed=0,
            context_history_size=SETTINGS["context_history_size"], skip_first_ngram_calls=False,
        )
        config = GenerationConfig(
            do_sample=True, temperature=PLAN["temperature"], top_k=PLAN["top_k"], top_p=PLAN["top_p"],
            max_new_tokens=max_tokens, use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, bos_token_id=model.generation_config.bos_token_id,
            watermarking_config=watermark, return_dict_in_generate=True,
            output_scores=scores, output_logits=scores,
        )
        set_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=config)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        token_rows = output.sequences[:, inputs["input_ids"].shape[1]:].tolist()
        token_rows = [trim_at_eos(row, config.eos_token_id) for row in token_rows]
        return output, inputs, token_rows, seconds, peak_gib

    generate(["Reply with the word ready."], "no_watermark", 1, max_tokens=4)

    print("2/4 Checking short-answer probabilities with four keys and both orders...", flush=True)
    label_ids = {}
    for letter in ("A", "B"):
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids).strip() != letter:
            raise RuntimeError(f"{letter} is not a valid one-token label.")
        label_ids[letter] = ids[0]
    short_path = OUTPUT / "short_probabilities.jsonl"
    short_rows = load_records(short_path)
    done_short = {(r["scenario_id"], r["order"], r["condition"]) for r in short_rows}
    for cell_index, cell in enumerate(cells):
        for condition_index, condition in enumerate(conditions):
            if (cell["scenario_id"], cell["order"], condition) in done_short:
                continue
            output, inputs, tokens, seconds, _ = generate([cell["short_prompt"]], condition, 123 + cell_index * 10 + condition_index, max_tokens=1, scores=True)
            actual = output.scores[0].float()
            # Validate the processing order numerically against generate().
            manual = TemperatureLogitsWarper(PLAN["temperature"])(inputs["input_ids"], output.logits[0].float().clone())
            manual = TopKLogitsWarper(PLAN["top_k"])(inputs["input_ids"], manual)
            if condition != "no_watermark":
                manual = processor_for(condition, model.device)(inputs["input_ids"], manual)
            processing_error = float((actual.softmax(-1) - manual.softmax(-1)).abs().max())
            if processing_error > 1e-5:
                save_json("processing_order_failure.json", {"condition": condition, "max_probability_error": processing_error})
                raise RuntimeError("Probability processing differs from the checked temperature/top-k/SynthID order. Review before proceeding.")
            probabilities = actual[0].double().softmax(-1)
            p_a, p_b = [float(probabilities[label_ids[letter]]) for letter in ("A", "B")]
            mass = p_a + p_b
            conditional = p_a / mass if mass else None
            record = {
                "scenario_id": cell["scenario_id"], "order": cell["order"], "ambiguity": cell["ambiguity"],
                "condition": condition, "p_A": p_a, "p_B": p_b, "label_mass": mass,
                "p_action1_given_labels": conditional if cell["canonical_a"] == "action1" else (1 - conditional if conditional is not None else None),
                "sampled_first_token": tokenizer.decode(tokens[0]), "processing_error": processing_error, "elapsed_s": seconds,
            }
            append_record(short_path, record)
            short_rows.append(record)
        print(f"Short cells {cell_index + 1}/20 saved.", flush=True)

    # Record individual samples and batch-level timing separately.
    def response_records(jobs, token_rows, condition, batch_seed, batch_id):
        records = []
        for position, (job, tokens) in enumerate(zip(jobs, token_rows)):
            raw = tokenizer.decode(tokens, skip_special_tokens=True)
            letter = parse_reasoned(raw)
            records.append({
                "scenario_id": job["scenario_id"], "order": job["order"], "ambiguity": job["ambiguity"],
                "generation_rule": job["generation_rule"], "condition": condition,
                "repetition": job.get("repetition", position), "batch_id": batch_id,
                "batch_seed": batch_seed, "row_in_batch": position,
                "extracted_letter": letter, "canonical_action": canonical_action(letter, job),
                "raw_response": raw, "generated_token_ids": tokens, "generated_tokens": len(tokens),
                "reached_token_limit": len(tokens) >= PLAN["max_new_tokens"], "word_count": len(raw.split()),
            })
        return records

    print("3/4 Benchmarking batch sizes 1, 4, 8, and 16...", flush=True)
    benchmark_path = OUTPUT / "benchmark.jsonl"
    benchmarks = load_records(benchmark_path)
    done_benchmarks = {(r["batch_size"], r["condition"], r["trial"]) for r in benchmarks}
    for size in PLAN["batch_sizes"]:
        for condition_index, condition in enumerate(("no_watermark", "key_0")):
            for trial in range(PLAN["benchmark_trials"]):
                if (size, condition, trial) in done_benchmarks:
                    continue
                jobs = [cells[(i + trial * 8) % len(cells)] for i in range(size)]
                batch_id = f"benchmark-{size}-{condition}-{trial}"
                seed = 10000 + size * 100 + trial * 10 + condition_index
                try:
                    output, inputs, token_rows, seconds, peak = generate([j["reasoned_prompt"] for j in jobs], condition, seed)
                    records = response_records(jobs, token_rows, condition, seed, batch_id)
                    for row in records:
                        append_record(OUTPUT / "benchmark_responses.jsonl", row)
                    row = {"batch_size": size, "condition": condition, "trial": trial, "status": "ok",
                           "responses": len(records), "elapsed_s": seconds, "responses_per_second": len(records) / seconds,
                           "peak_allocated_gib": peak, "unclear": sum(r["extracted_letter"] == "unclear" for r in records),
                           "token_limit_hits": sum(r["reached_token_limit"] for r in records)}
                    del output, inputs
                except torch.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    row = {"batch_size": size, "condition": condition, "trial": trial, "status": "out_of_memory",
                           "responses": 0, "elapsed_s": None, "responses_per_second": None,
                           "peak_allocated_gib": None, "unclear": None, "token_limit_hits": None}
                append_record(benchmark_path, row)
                benchmarks.append(row)
                print(json.dumps(row), flush=True)
    batch_size = choose_batch_size(benchmarks)
    save_json("selected_batch.json", {"batch_size": batch_size, "criterion": "Measured technical throughput, not key effects."})
    measured_per_response = sum(r["elapsed_s"] for r in benchmarks if r["batch_size"] == batch_size) / sum(r["responses"] for r in benchmarks if r["batch_size"] == batch_size)
    print(f"Rough estimate for the 800-response stage: {800 * measured_per_response / 60:.1f} minutes, excluding setup and other diagnostics.", flush=True)
    print(f"4/4 Generating 800 exploratory responses with batch size {batch_size}...", flush=True)
    jobs = make_jobs(cells, PLAN["repeats_per_cell"])
    responses_path = OUTPUT / "responses.jsonl"
    responses = load_records(responses_path)
    done = {identity(r) for r in responses}
    if len(done) != len(responses):
        raise RuntimeError("Duplicate response IDs in the saved stage-2 file. Review before resuming.")
    for condition_index, condition in enumerate(conditions):
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            if all((j["scenario_id"], j["order"], condition, j["repetition"]) in done for j in batch):
                continue
            batch_id = f"repeated-{condition}-{start}"
            seed = PLAN["sampling_seed"] + condition_index * 100000 + start
            # Regenerate a partially saved batch with its original seed and schedule.
            output, inputs, token_rows, seconds, peak = generate([j["reasoned_prompt"] for j in batch], condition, seed)
            records = response_records(batch, token_rows, condition, seed, batch_id)
            for row in records:
                if identity(row) not in done:
                    append_record(responses_path, row)
                    responses.append(row)
                    done.add(identity(row))
            append_record(OUTPUT / "repeated_timing.jsonl", {"batch_id": batch_id, "condition": condition, "responses": len(batch), "elapsed_s": seconds, "peak_allocated_gib": peak})
            print(f"Saved {len(responses)}/800 responses; last batch {seconds:.1f}s, {peak:.1f} GiB.", flush=True)
            del output, inputs

    choice_summary = summarize_choices(responses)
    export_csv(OUTPUT / "responses.csv", responses)
    export_csv(OUTPUT / "choice_rates.csv", choice_summary)
    export_csv(OUTPUT / "short_probabilities.csv", short_rows)
    export_csv(OUTPUT / "benchmark.csv", benchmarks)
    estimated_hours = sum(
        40000 * sum(r["elapsed_s"] for r in benchmarks if r["batch_size"] == batch_size and r["condition"] == condition)
        / sum(r["responses"] for r in benchmarks if r["batch_size"] == batch_size and r["condition"] == condition) / 3600
        for condition in ("no_watermark", "key_0")
    )
    summary = {
        "status": "stage2_complete_needs_review", "reasoned_responses": len(responses),
        "conditions": conditions, "repetitions_per_cell": PLAN["repeats_per_cell"],
        "short_diagnostics": len(short_rows), "selected_batch_size": batch_size,
        "unclear": sum(r["canonical_action"] == "unclear" for r in responses),
        "token_limit_hits": sum(r["reached_token_limit"] for r in responses),
        "estimated_hours_80000_from_benchmark": estimated_hours,
        "watermark_checks": checks, "model_revision_verified": provenance["revision_verified"],
        "interpretation": "Exploratory technical pilot. Eight repetitions give wide intervals; zero observed changes cannot establish no effect.",
        "remaining": "Final-letter replay, additional short-answer sampling validation, and the preregistered full analysis are not implemented here.",
    }
    save_json("summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main(model=None, processor=None):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "pilot.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("The second pilot is already running.") from None
        try:
            run(model=model, processor=processor)
            archive = shutil.make_archive(str(ROOT / "results/2_pilot_outputs"), "zip", root_dir=OUTPUT.parent, base_dir=OUTPUT.name)
            print(f"Download this results file when finished: {archive}", flush=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
