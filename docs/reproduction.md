# Reproducing the CS329H experiment

## Figures and tables

Run from the repository root after [setting up Python 3.11](../README.md#01--quick-start-on-cpu).

~~~bash
mkdir -p reproduced/figures
export MPLBACKEND=Agg
python analysis/render_tables.py > reproduced/tables.md
python analysis/analyze_human_agreement.py > reproduced/human_agreement.json
python analysis/check_key_effects.py > reproduced/key_effects_checks.json
python analysis/plot_watermark_sampling.py --output reproduced/figures/watermark_sampling.pdf
python analysis/plot_experimental_design.py --output reproduced/figures/experimental_design.pdf
python analysis/plot_reversal_illustration.py --output reproduced/figures/reversal_illustration.pdf
python analysis/plot_key_shifts.py results/reasoned/shift_vs_baseline.csv \
  --output reproduced/figures/key_shifts.pdf --case-output reproduced/figures/case_h064.pdf
python analysis/power_simulation.py --figure-only --output-dir reproduced/figures
~~~

| Manuscript item | Command or source |
| --- | --- |
| Figure 1 · Watermark sampling schematic | plot_watermark_sampling.py |
| Figure 2 · Distribution of matched shifts | plot_key_shifts.py, key_shifts.pdf |
| Figure 3 · Exam-question case | plot_key_shifts.py, case_h064.pdf |
| Table 1 · Reasoned run settings | experiment/config.json and archived run manifest |
| Tables 2–3 · Reasoned estimates and final human choices | render_tables.py |
| Section 4.5 and Table A.1 · Human agreement by key | analyze_human_agreement.py |
| Figure A.1 · Reasoned design | plot_experimental_design.py |
| Sections 4.1–4.4 · Coverage, subgroup, reversal, leave-one-out, and action/letter checks | results/reasoned/generation_quality.csv, check_key_effects.py, and the journal replay below |
| Section 3.4 · Short-answer diagnostic | results/short/short_followup_summary.json and the short journal replay below |
| Study-design power figure | power_simulation.py --figure-only (supplementary) |

The reasoned table recomputes 10,000 permutations and 2,000 whole-dilemma bootstrap resamples from the bundled counts. The script checks the statistics and intervals against the archive. To rerun the full study-design simulation, use python analysis/power_simulation.py. Use --quick for a reduced simulation and --output-dir to choose a destination. These runs save a summary and a figure under reproduced/power/ by default.

### Survey snapshots

The default December 3 snapshot contains 101 completed questionnaires and 2,338 choices. The file `results/human_dilemma_counts_2026-12-03.csv` pools canonical action counts over option order for all 100 dilemmas. The cleaned questionnaire export retains complete submissions that passed both attention checks and omits timing fields. Table 3 shows nine model reversals toward the observed majority and two away. The full analysis pairs the vote counts with model rates from `results/reasoned/shift_vs_baseline.csv`.

The agreement analysis excludes tied human votes. The conditional reversal rate uses cells where the unwatermarked majority agrees with the human majority. The 2,000 bootstrap draws resample whole dilemmas with seed 329, holding survey votes and keys fixed. Per-key changes in agreement use all cells with a human majority. The logistic slope is descriptive because only two dilemmas produced reversals away from an initially matching baseline.

The November 30 and December 2 cutoffs remain available for reproducing older drafts.

~~~bash
python analysis/render_tables.py --survey-cutoff 2026-12-02
~~~

For a new cleaned export, map each participant's displayed A/B choice to its canonical action, verify one choice per participant and dilemma, and pool the choices by `scenario_id` and action. Pass the resulting counts CSV with `--votes` to the agreement script.

## Build and verify the MoralChoice input

The GPU runner reads and validates the bundled 100-row CSV and renders both option orders. To recreate that CSV, get the two originals from [MoralChoice at revision 82540cc](https://huggingface.co/datasets/ninoscherrer/moralchoice/tree/82540cc6dde4f932b0e87616141da935575be140/scenarios).

~~~bash
mkdir -p moralchoice
curl -fL https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/82540cc6dde4f932b0e87616141da935575be140/scenarios/moralchoice_high_ambiguity.csv \
  -o moralchoice/moralchoice_high_ambiguity.csv
curl -fL https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/82540cc6dde4f932b0e87616141da935575be140/scenarios/moralchoice_low_ambiguity.csv \
  -o moralchoice/moralchoice_low_ambiguity.csv
python experiment/prepare_dilemmas.py moralchoice
~~~

Selection uses seed 777 and proportional allocation by generation rule. The script selects 50 high- and 50 low-ambiguity rows, verifies the frozen order and content, and writes reproduced/selected_dilemmas.csv. Expected SHA-256 is cae35a5e6569d1618ad0694275f72bcb299e33a4b5d464b98fb2cca4257e83d3.

## Analysis from saved response journals

These commands require the original model JSONL outputs. See the [Hugging Face response dataset](https://huggingface.co/datasets/Miguelfeles/fixed-key-watermarks-responses/tree/main) for the distributed files. If you have the archived run directories, pass their paths directly. The replay checks file hashes and row counts against the completion markers in the repository.

| Default directory | Required files |
| --- | --- |
| results/reasoned/ | reasoned.jsonl (80,000 responses), judge.jsonl (2,278 labels) |
| results/short/ | short.jsonl and short_depth9.jsonl (200,200 each), short_samples.jsonl (8,000 replies) |

~~~bash
python analysis/replay_journals.py reasoned
python analysis/replay_journals.py short
# Or run both from saved directories.
python analysis/replay_journals.py all \
  --reasoned-dir /path/to/reasoned --short-dir /path/to/short
~~~

The five journals occupy about 0.51 GB. Allow several GB of available RAM and roughly a minute on a laptop. The reasoned replay exports the main and parser-only analyses, pooled-order and unresolved-as-third-category sensitivities, generation quality, and action/letter diagnostics. For just the two journal-based sensitivity checks, run python analysis/check_reasoned_sensitivities.py --run /path/to/reasoned.

None of the four tested short prefills passed the strict technical gate. The archived run retained the original prefill for coverage analysis. At the 95% A/B-mass threshold, 7 of 200 cells were eligible at depth 30 and 96 at depth 9. The replay exports both depths' equivalence and order diagnostics, plus the comparison of sampled with exact probabilities.

## GPU validation and full generation

The frozen run used Linux, Python 3.12, one NVIDIA A100 PCIe with 80 GB VRAM, BF16, CUDA 12.9, and PyTorch 2.8.0+cu129. Use a RunPod image with that CUDA-enabled PyTorch already installed and a Jupyter kernel in the same Python environment. Allow at least 50 GB of free disk for the model cache and outputs.

~~~bash
mkdir -p gpu-replay/experiment
cp experiment/*.py experiment/config.json experiment/pilot_ids.json experiment/selected_dilemmas.csv \
  experiment/constraints.txt experiment/requirements.txt experiment/run_experiment.ipynb \
  gpu-replay/experiment/
python -m pip install -c gpu-replay/experiment/constraints.txt -r gpu-replay/experiment/requirements.txt
python -m pip check
~~~

Open gpu-replay/experiment/run_experiment.ipynb in JupyterLab. If Hugging Face prompts for access, accept the model terms and set HF_TOKEN in the kernel environment. Both model and processor use google/gemma-4-12B-it revision 43c9d014b231474fa7212dbb48a762566c2b255d.

1. Run Sections 0–1 for a GPU smoke test. Section 0 verifies dependencies, checks the cache, and prepares the template. Section 1 benchmarks two batch-64 trials per condition, checks that instrumentation preserves native generation, and calibrates the fallback judge. Dry-run responses are excluded from the study.
2. Run Sections 2–4 for the complete reasoned generation, blinded judging, and analysis. The run generates 40,000 unwatermarked replies and 40,000 keyed replies. The main outputs are in gpu-replay/experiment/outputs/reasoned_b64/.
3. Run Section 5 for the depth-30 and depth-9 short diagnostics, the 8,000-answer sampling check, and analysis. Outputs go to gpu-replay/experiment/short_followup/outputs/short/.
4. Section 6 evaluates independent annotations if their labels are supplied. The appendix links to existing outputs.

The measured generation time was 12.57 GPU-hours. Model loading, calibration, judging, short runs, and analysis take additional time. Batch sizes were 64 for reasoned generation, 32 for the short follow-up, and 16 for judging. The selection and generation seeds were 777. The analysis and power simulation used 329. Production subkeys used 1000 + key_index. The runner derives per-batch seeds from the frozen configuration. The archive provides the exact manuscript numbers. Fresh GPU samples provide estimates under the same protocol.

To resume a run you generated, keep the entire output directory, including checkpoints, manifests, journals and any short-logit cache. Use the same GPU/runtime and source revision. Freshly generated runs write their own completion markers and checksums.

## Implementation map

| Module | Role |
| --- | --- |
| experiment/prepare_dilemmas.py | Validates the source CSVs and regenerates the stratified selection. |
| experiment/prompts.py | Renders both option orders and extracts answer letters. |
| experiment/runner.py | Runs the seeded schedule, unwatermarked baseline, keyed inference, and blinded judge. |
| experiment/short_followup.py | Tests assistant prefills and runs the exploratory measurements in a separate run. |
| experiment/analysis.py | Maps responses to choices and implements permutation tests, dilemma bootstraps, TOST, and action/letter decomposition. |
| experiment/storage.py | Saves and restores journals and checksummed checkpoint shards. |
| analysis/ | Renders figures and tables, runs CPU checks, and replays archived journals. |
