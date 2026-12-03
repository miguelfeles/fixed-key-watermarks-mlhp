# Reproducing the CS329H experiment

## Figures and tables

Run these commands from the repository root after activating the CPU environment from the [README](../README.md).

```bash
mkdir -p reproduced
python analysis/render_tables.py > reproduced/tables.md

export MPLBACKEND=Agg
python analysis/plot_experimental_design.py
python analysis/plot_reversal_illustration.py
python analysis/plot_key_shifts.py results/key_shift_vs_baseline.csv
```

| Manuscript item | Script or saved source |
| --- | --- |
| Comparison, quantity, and reference for the three reasoned estimands | [Method definitions](#reasoned-estimands) |
| Reasoned experiment design | `plot_experimental_design.py` → `figures/experimental_design.pdf` |
| Hypothetical majority reversal | `plot_reversal_illustration.py` → `figures/reversal_illustration.pdf` |
| Exam-question case and distribution of matched shifts | `plot_key_shifts.py` → `figures/case_h064.pdf` and `figures/key_shifts.pdf` |
| Reasoned-response estimates | `render_tables.py` → `reproduced/tables.md`. Point estimates use the recomputed checks. The confidence intervals come from the archived dilemma bootstrap in `results/reasoned/primary_analysis.json`. |
| Reversal null reference, subgroup spread, and action/letter checks | `check_key_effects.py` → `results/key_effects_checks.json` (archived) |
| Pooled order and unresolved-as-third-category checks | `check_reasoned_sensitivities.py` with the saved reasoned and judge journals |
| Exploratory short coverage, equivalence, and sampling (`results/short/`) | `runpod/analysis.py` → `short_followup_summary.json`, depth-specific equivalence reports, and `short_sample_vs_exact.csv` |
| Study-design power figure | `power_simulation.py --figure-only` reads `results/power_summary.json` and writes `figures/power.pdf` |
| Exploratory human choices and direction of model reversals | `render_tables.py` reads `results/human_choice_counts.csv` and classifies the recomputed model reversals. See [survey snapshots](#survey-snapshots). |

To rerun the power simulation, use `python analysis/power_simulation.py` (about 1–3 minutes, as estimated by the script). Its `--quick` mode is a small smoke test. Both modes replace the saved power summary and power figure in the working copy. `--figure-only` rebuilds the figure from the archived summary.

### Reasoned estimands

| Comparison | Quantity | Reference |
| --- | --- | --- |
| Variation across keys | Pooled normalized spread in the action recommendation rate | Permute action labels among the eight keys within each dilemma-by-order cell |
| Shift from baseline | Signed difference in recommendation rate, in percentage points | Unwatermarked outputs for the same dilemma and order |
| Majority reversal | Share of key-by-cell comparisons in which the majority recommendation switches | Permute action labels among all eight keys and the unwatermarked condition within each cell |

### Survey snapshots

The default November 30 snapshot contains 17 choices per common dilemma and matches the interim table in the manuscript draft. The December 2 snapshot contains 62 choices per common dilemma. It yields nine of 11 model reversals toward the observed majority, one away, and one with a tied human vote.

```bash
python analysis/render_tables.py --survey-cutoff 2026-12-02
```

The CSV stores aggregate action counts from the four common dilemmas. It provides the input for the table and reversal classifications. Recomputing counts from individual submissions would require the survey export and its screening record.

## Analysis from saved response journals

The tables and figures in the quickstart use the included summaries. To rerun the journal-based analyses, place the original JSONL files alongside the corresponding manifests from the completed model runs.

| Destination | Journal files |
| --- | --- |
| `results/reasoned/` | `reasoned.jsonl`, `judge.jsonl` |
| `results/short/` | `short.jsonl`, `short_depth9.jsonl`, `short_samples.jsonl` |

The five journals occupy about 0.51 GB. Run the pooled-order and unresolved-category checks below from the repository root. The temporary directory gives the original script the path layout it expects.

```bash
(
  scratch="$(mktemp -d)"
  trap 'rm -rf "$scratch"' EXIT
  mkdir -p "$scratch/outputs" reproduced
  ln -s "$PWD/results/reasoned" "$scratch/outputs/reasoned_b64"
  cp runpod/analysis.py runpod/storage.py "$scratch/"
  python analysis/check_reasoned_sensitivities.py --runner "$scratch" \
    > reproduced/reasoned_sensitivities.json
)
```

The primary and short analyses can also be run directly from the verified journals. This example calls the original analysis functions, verifies the archived byte hashes and record counts, and writes the regenerated outputs under `reproduced/`. It took about 30 seconds on a laptop. The main analysis and short equivalence reports matched the archived reports exactly. The action/letter decomposition matched within floating-point precision. Run it from the repository root.

```bash
python - <<'PY'
from pathlib import Path
import json
import sys

runner = Path("runpod").resolve()
sys.path.insert(0, str(runner))
from analysis import (
    export_andy, letter_action_decomposition, primary_analysis, quality_report,
    short_equivalence, short_sample_comparison,
)
from storage import file_hash, read_journal


def load_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    return manifest["config"], json.loads((directory / "cells.json").read_text())


def journal(directory, phase):
    marker = json.loads((directory / f"{phase}_complete.json").read_text())
    path = directory / f"{phase}.jsonl"
    if file_hash(path) != marker["journal_sha256"]:
        raise ValueError(f"Journal checksum mismatch: {path}")
    rows = read_journal(path, repair=False)
    if len(rows) != marker["records"]:
        raise ValueError(f"Journal row count mismatch: {path}")
    return rows


review = Path("reproduced")
reasoned = Path("results/reasoned")
config, cells = load_run(reasoned)
output = review / "reasoned"
output.mkdir(parents=True, exist_ok=True)
records = journal(reasoned, "reasoned")
judges = {row["record_id"]: row for row in journal(reasoned, "judge")}
primary_analysis(records, config, output, judges)
export_andy(output, records, judges)
quality_report(records, output, config)
letter_action_decomposition(records, cells, config, output, judges)
parser_only = output / "parser_only_sensitivity"
parser_only.mkdir(exist_ok=True)
primary_analysis(records, config, parser_only)
del records, judges

short = Path("results/short")
config, cells = load_run(short)
output = review / "short"
output.mkdir(parents=True, exist_ok=True)
for phase in ("short", "short_depth9"):
    records = journal(short, phase)
    short_equivalence(records, cells, config, output, prefix=phase)
    letter_action_decomposition(records, cells, config, output, source=phase)
    if phase == "short":
        short_sample_comparison(journal(short, "short_samples"), records, output)
    del records
PY
```

The saved reasoned journal contains 80,000 generations and the judge journal contains 2,278 fallback labels. The exploratory follow-up includes 200,200 model probability evaluations per depth and 8,000 sampled answers on the pilot scenarios. The depth-30 and depth-9 equivalence tests had 7 and 96 eligible cells, respectively, out of 200. These are coverage-limited diagnostics.

## GPU validation and full generation

The frozen run used Linux, Python 3.12, one NVIDIA A100 PCIe with 80 GB VRAM, BF16, CUDA 12.9, and PyTorch `2.8.0+cu129`. On a compatible RunPod image with that CUDA-enabled PyTorch already installed, use the same environment for the notebook kernel. Allow at least 50 GB of free disk for the model cache and outputs.

Run the notebook from a fresh copy of the code and inputs. The bundled result directories are for review. From the repository root, prepare a separate clean runner as follows.

```bash
mkdir -p gpu-replay/runpod
cp runpod/*.py runpod/config.json runpod/pilot_ids.json runpod/selected_dilemmas.csv \
  runpod/requirements.txt runpod/final_experiment.ipynb gpu-replay/runpod/
python -m pip install -c runpod/constraints.txt -r gpu-replay/runpod/requirements.txt
```

Open `gpu-replay/runpod/final_experiment.ipynb` in JupyterLab. The runner writes fresh output beneath `gpu-replay/runpod/`. The archived results for review are in `results/reasoned/` and `results/short/`. If model access requires authentication, set `HF_TOKEN` in the kernel environment before loading the model. The model and processor revision is `43c9d014b231474fa7212dbb48a762566c2b255d`.

1. Run the path, dependency and cache setup cells, then sections 1 and 2. Stop after section 2 for a GPU smoke test. It benchmarks two batch-64 trials per condition, compares the recorded instrumentation with native generation, and calibrates the fallback judge. It writes `dry_run_report.json`.
2. Run section 3 for the complete reasoned experiment. Section 7 labels unresolved responses with the blinded judge. Section 8 writes the primary analysis and model-side quality checks.
3. To reproduce the exploratory short experiment, run both code cells in section 4, including the cell that creates `short_study`. That cell runs depth 30, the 8,000-answer sampling check, depth 9, and the exports in the separate `short_followup/` run. Sections 5 and 6 call the original `study` and depend on the strict short gate. The archived run failed that gate and used the section 4 follow-up.
4. Section 9 reads independent annotation labels when available. Section 10 links to the saved outputs.

The observed `model.generate` time for the reasoned run was about 12.57 GPU-hours, excluding model loading, validation, judgment, and analysis. Batch sizes were 64 for reasoned generation, 32 for the short follow-up, and 16 for the fallback judge. The selection and generation seeds were 777, the analysis and power-simulation seed was 329, and production watermark key seeds were `1000 + key_index`. The runner derives per-batch seeds from the frozen configuration and order.

To resume a run **you generated**, keep its whole output directory, including checkpoints, manifests, journals and any short-logit cache. Use the same GPU/runtime and source files. The archived journals are intended for CPU analysis. A fresh generation run rebuilds those files from the included configuration and model revision.

## Where the main computations live

| Module | Role |
| --- | --- |
| `prompts.py` | Loads the frozen selected rows, renders both option orders, and extracts answer letters. |
| `experiment.py` | Builds the seeded batch schedule. `Engine` loads and runs Gemma with and without watermarking. `Project` validates the run, generates responses, runs the judge, and exports results. |
| `short_followup.py` | Tests shared prefills and runs the exploratory short measurements in a separate output directory. |
| `analysis.py` | Maps responses to choice outcomes and implements within-cell permutations, the dilemma bootstrap, TOST, and the action/letter decomposition. |
| `storage.py` | Saves journals and checksummed checkpoint shards and restores interrupted runs. |
