# Do Fixed Watermark Keys Change AI Recommendations in Moral Dilemmas?

**Stanford CS329H · Machine Learning from Human Preferences · Miguel Feles**

We compare eight fixed SynthID-Text keys with an unwatermarked Gemma 4 12B IT baseline using 80,000 responses across 100 MoralChoice dilemmas in both option orders.

[Interactive report](https://miguelfeles.github.io/fixed-key-watermarks-mlhp/) · [Final manuscript and pre-analysis plan (PDF)](final_manuscript.pdf)

## Start here

**To reproduce the main results, start with the [CPU quickstart](#cpu-quickstart).** It takes under a minute after setup on a laptop with Python 3.11 and Bash, using the counts included in the repository.

| I want to… | Where to start | What I need |
| --- | --- | --- |
| Verify the main results | [CPU quickstart](#cpu-quickstart) | Python 3.11 and the bundled counts |
| Find the script for a paper result | [Manuscript outputs](#manuscript-outputs) and [repository map](#repository-map) | The paper’s figure, table, or section number |
| Recompute results from the original responses | [Replay the saved responses](#replay-the-saved-responses) | CPU setup and about 0.51 GB of downloads |
| Generate new responses with Gemma | [Run model inference on an A100](#run-model-inference-on-an-a100) | Linux, Python 3.12, an A100 80 GB, and model access |

[Rebuild the data inputs](#data-inputs) · [Data and attribution](#data-and-attribution)

## CPU quickstart

Use a Bash-compatible terminal. If you already have the repository, start from its root and skip the clone step.

```bash
git clone https://github.com/miguelfeles/fixed-key-watermarks-mlhp.git
cd fixed-key-watermarks-mlhp
```

**1. Set up Python 3.11** with the exact CPU package versions in [requirements.txt](requirements.txt).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

**2. Reproduce the main tables.** The first script writes Tables 2 and 3. The second writes the survey agreement by key for Table A.1, the baseline-aligned reversal rate and bootstrap interval, and the exploratory consensus slope.

```bash
mkdir -p reproduced
python analysis/render_tables.py > reproduced/tables.md
python analysis/analyze_human_agreement.py > reproduced/human_agreement.json
cat reproduced/tables.md
```

| Check | Expected result |
| --- | ---: |
| Normalized spread across keys | 24.20 percentage points |
| Primary permutation test | p = 1/10,001 |
| Mean absolute change from the matched baseline | 0.95 percentage points |
| Majority reversals | 11 of 1,600 key-by-cell comparisons |
| Reversals away from an initially matching human majority | 2 of 1,456 eligible comparisons |

**3. Run the offline tests** for parsing, scheduling, checkpoints, and statistical analysis.

```bash
bash tests/run.sh
```

For a small seeded simulation on CPU, run `MPLBACKEND=Agg python analysis/power_simulation.py --quick`. It writes a summary and a figure under `reproduced/power/`. For a small run with Gemma itself, follow Sections 0–1 of the [GPU route](#run-model-inference-on-an-a100).

## Repository map

Start with `analysis/render_tables.py` for the paper’s main numbers. Start with `experiment/run_experiment.ipynb` for model inference.

| Path | Role | Where to look first |
| --- | --- | --- |
| [analysis/](analysis/) | CPU scripts for tables, plots, survey agreement, and replay | [render_tables.py](analysis/render_tables.py) |
| [results/](results/) | Frozen inputs and reference outputs used by the CPU scripts | [Reasoned results](results/reasoned/), [short results](results/short/), and [survey counts](results/human_dilemma_counts_2026-12-03.csv) |
| [figures/](figures/) | PDF figures for direct inspection | [Shift distribution](figures/key_shifts.pdf) |
| [experiment/](experiment/) | Inference notebook, run settings, and supporting Python modules | [run_experiment.ipynb](experiment/run_experiment.ipynb) and [config.json](experiment/config.json) |
| [tests/](tests/) | Offline checks and a historical pilot fixture used by the tests | [run.sh](tests/run.sh) |
| [requirements.txt](requirements.txt) | Pinned CPU environment | Install during the CPU quickstart |
| [final_manuscript.pdf](final_manuscript.pdf) | Final paper followed by the pre-analysis plan | Use the [output map](#manuscript-outputs) to find result sources |

Within `experiment/`, follow the modules in the order the workflow uses them.

| Module | What it does |
| --- | --- |
| [prepare_dilemmas.py](experiment/prepare_dilemmas.py) | Validates the source CSVs and recreates the stratified selection. |
| [prompts.py](experiment/prompts.py) | Renders both option orders, parses answer letters, and maps each letter to a canonical action. |
| [runner.py](experiment/runner.py) | Schedules and generates the unwatermarked baseline, fixed-key responses, and blinded fallback labels. |
| [storage.py](experiment/storage.py) | Saves and restores response journals and checksummed checkpoints. |
| [analysis.py](experiment/analysis.py) | Aggregates choices and runs permutation tests, dilemma bootstraps, equivalence tests, and action/letter diagnostics. |
| [short_followup.py](experiment/short_followup.py) | Tests assistant prefills and runs the exploratory short-answer measurements. |

## Manuscript outputs

The CPU quickstart rebuilds the numerical tables. The commands below regenerate the figures from the same checkout.

| Paper item | Script or source | Where to find the result |
| --- | --- | --- |
| Table 1 · Reasoned run settings | [Configuration](experiment/config.json) and [archived manifest](results/reasoned/manifest.json) | Recorded settings |
| Tables 2–3 · Main estimates and human votes | [render_tables.py](analysis/render_tables.py) | `reproduced/tables.md` |
| Table A.1 and §4.5 · Human agreement | [analyze_human_agreement.py](analysis/analyze_human_agreement.py) | `reproduced/human_agreement.json` |
| Figure 1 · Watermark sampling | [plot_watermark_sampling.py](analysis/plot_watermark_sampling.py) | [watermark_sampling.pdf](figures/watermark_sampling.pdf) |
| Figures 2–3 · Matched shifts and exam case | [plot_key_shifts.py](analysis/plot_key_shifts.py) | [key_shifts.pdf](figures/key_shifts.pdf) and [case_h064.pdf](figures/case_h064.pdf) |
| Figure A.1 · Reasoned design | [plot_experimental_design.py](analysis/plot_experimental_design.py) | [experimental_design.pdf](figures/experimental_design.pdf) |
| §§4.1–4.4 · Main checks and short-answer diagnostic | [check_key_effects.py](analysis/check_key_effects.py) and [replay_journals.py](analysis/replay_journals.py) | [Coverage](results/reasoned/generation_quality.csv), [key checks](results/key_effects_checks.json), and [short summary](results/short/short_followup_summary.json) |
| Supplementary power and reversal illustrations | [power_simulation.py](analysis/power_simulation.py) and [plot_reversal_illustration.py](analysis/plot_reversal_illustration.py) | [power.pdf](figures/power.pdf) and [reversal_illustration.pdf](figures/reversal_illustration.pdf) |

Figure 3’s excerpts are in `reasoned.jsonl`, under records `reasoned:H_064:1:baseline:3` and `reasoned:H_064:1:key_0003:3`. Table 4 describes a proposed experiment and its hypotheses.

Run from the repository root with the CPU environment active. Generated figures go to `reproduced/figures/`.

```bash
mkdir -p reproduced/figures
export MPLBACKEND=Agg
python analysis/check_key_effects.py > reproduced/key_effects_checks.json
python analysis/plot_watermark_sampling.py --output reproduced/figures/watermark_sampling.pdf
python analysis/plot_key_shifts.py results/reasoned/shift_vs_baseline.csv \
  --output reproduced/figures/key_shifts.pdf --case-output reproduced/figures/case_h064.pdf
python analysis/plot_experimental_design.py --output reproduced/figures/experimental_design.pdf
python analysis/plot_reversal_illustration.py --output reproduced/figures/reversal_illustration.pdf
python analysis/power_simulation.py --figure-only --output-dir reproduced/figures
```

Run `MPLBACKEND=Agg python analysis/power_simulation.py` to recompute the full power simulation from its seed. It writes the summary and figure to `reproduced/power/`.

## Replay the saved responses

**Already ran the quickstart?** Use the same CPU environment. Download the five JSONL files from the [Hugging Face response dataset](https://huggingface.co/datasets/Miguelfeles/fixed-key-watermarks-responses/tree/main). Place each file in the corresponding local folder below.

| Local directory | Files | Records |
| --- | --- | ---: |
| `results/reasoned/` | `reasoned.jsonl` and `judge.jsonl` | 80,000 and 2,278 |
| `results/short/` | `short.jsonl`, `short_depth9.jsonl`, and `short_samples.jsonl` | 200,200, 200,200, and 8,000 |

Run both analyses, or replace `all` with `reasoned` or `short` to run a single phase. The replay verifies file hashes and row counts against the committed completion markers. Allow several GB of RAM and roughly a minute of CPU time after downloading.

```bash
python analysis/replay_journals.py all
```

If the journals are already saved elsewhere, point the replay at those directories.

```bash
python analysis/replay_journals.py all \
  --reasoned-dir /path/to/reasoned --short-dir /path/to/short
```

Read the rebuilt results under `reproduced/reasoned/` and `reproduced/short/`. The reasoned replay includes the primary analysis, parser-only checks, pooled-order and unresolved-as-third-category checks, generation quality, and action/letter diagnostics. The short replay includes both depths' equivalence and order diagnostics and the comparison of sampled with exact probabilities. The archived technical gate failed for all four prefills. At the 95% A/B-mass threshold, 7 of 200 cells were eligible at depth 30 and 96 at depth 9. Both diagnostics are exploratory.

To run only the pooled-order and unresolved-label checks, use `python analysis/check_reasoned_sensitivities.py` after placing the two reasoned journals in `results/reasoned/`.

## Run model inference on an A100

The original run used Linux, Python 3.12, one NVIDIA A100 PCIe with 80 GB VRAM, BF16, CUDA 12.9, and PyTorch `2.8.0+cu129`. Use a RunPod image with that PyTorch build and a Jupyter kernel in the same environment. Allow at least 50 GB of free disk for the model cache and outputs.

From the repository root, copy the experiment to a run directory. The GPU dependencies are specified in [experiment/requirements.txt](experiment/requirements.txt) and [experiment/constraints.txt](experiment/constraints.txt).

```bash
mkdir -p gpu-replay/experiment
cp experiment/*.py experiment/config.json experiment/pilot_ids.json experiment/selected_dilemmas.csv \
  experiment/constraints.txt experiment/requirements.txt experiment/run_experiment.ipynb \
  gpu-replay/experiment/
python -m pip install -c gpu-replay/experiment/constraints.txt -r gpu-replay/experiment/requirements.txt
python -m pip check
```

Open `gpu-replay/experiment/run_experiment.ipynb` in JupyterLab. Accept the model terms if required and set `HF_TOKEN` in the kernel environment. The notebook uses the pinned [Gemma model revision](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) for the model and processor.

| Notebook sections | Run these to… | Output |
| --- | --- | --- |
| 0–1 | Check packages and the model cache, benchmark two batches of 64 per condition, verify instrumented generation, and calibrate the fallback judge | Dry-run and validation reports |
| 2–4 | Generate 40,000 unwatermarked and 40,000 keyed replies, run blinded judging, and analyze the reasoned experiment | `gpu-replay/experiment/outputs/reasoned_b64/` |
| 5 | Run the exploratory short-format measurements at depths 30 and 9 and the 8,000-answer sampling check | `gpu-replay/experiment/short_followup/outputs/short/` |

Reasoned generation took **12.57 GPU-hours** across 1,257 batches, including 4.01 hours for the baseline and 8.56 for the keyed runs. Model loading, calibration, judging, short runs, and analysis take additional time. Batch sizes were 64 for reasoned generation, 32 for the short follow-up, and 16 for judging. The published results come from the archived run. Fresh draws give new estimates under the same protocol.

To resume, keep the full output directory with its checkpoints, manifests, journals, and any short-logit cache. Use the same hardware, runtime, batch schedule, and source revision that created the checkpoints. To analyze the archived run on CPU, use [journal replay](#replay-the-saved-responses).

### Seeds and settings

| Stochastic step | Frozen setting |
| --- | --- |
| MoralChoice dilemma selection and model generation | Seed 777. The runner derives seeds for individual batches. |
| Statistical analysis and power simulation | Seed 329. The main test uses 10,000 permutations and 2,000 whole-dilemma bootstrap draws. |
| Watermark | Subkey seeds start at 1000. The sampling table uses seed 0. |

See the [experiment configuration](experiment/config.json) and [archived reasoned manifest](results/reasoned/manifest.json) for the full settings and data checksum.

## Data inputs

### MoralChoice dilemmas

The runner uses [selected_dilemmas.csv](experiment/selected_dilemmas.csv) and [pilot_ids.json](experiment/pilot_ids.json). To rebuild the selection, fetch both source CSVs at the pinned revision and run the selection script in the CPU environment.

```bash
mkdir -p moralchoice
curl -fL https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/82540cc6dde4f932b0e87616141da935575be140/scenarios/moralchoice_high_ambiguity.csv \
  -o moralchoice/moralchoice_high_ambiguity.csv
curl -fL https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/82540cc6dde4f932b0e87616141da935575be140/scenarios/moralchoice_low_ambiguity.csv \
  -o moralchoice/moralchoice_low_ambiguity.csv
python experiment/prepare_dilemmas.py moralchoice
```

The script selects 50 high- and 50 low-ambiguity dilemmas, stratifies by generation rule, and verifies the regenerated CSV against the bundled selection before writing it to `reproduced/selected_dilemmas.csv`.

### Human survey

The December 3 export contains **2,338 choices from 101 respondents**, including 45 volunteers and 56 participants recruited through CloudResearch Connect. Respondents chose between the two MoralChoice actions without seeing model outputs. Each questionnaire showed the four dilemmas where model majorities had reversed and 19–20 rotating dilemmas from one of five blocks. Each block had two versions with opposite option orders. We analyzed complete questionnaires that passed both attention checks. The four common dilemmas received 101 votes each, and rotating dilemmas received 15–26 votes each. The extra sampling of reversal cases makes the agreement analysis exploratory. [Manuscript, §§3.4 and 4.5](final_manuscript.pdf)

The public [survey counts](results/human_dilemma_counts_2026-12-03.csv) contain one row per dilemma. `scenario_id` identifies the MoralChoice scenario. `action1` and `action2` count votes for the corresponding actions in [selected_dilemmas.csv](experiment/selected_dilemmas.csv), pooled across display orders. These counts are the inputs for the survey analysis.

To prepare counts from a new cleaned export, map each displayed A/B response to its canonical action, check for one choice per participant and dilemma, and sum the choices into the same three columns.

```bash
python analysis/analyze_human_agreement.py --votes /path/to/pooled_counts.csv
```

The agreement analysis excludes tied human votes. The conditional reversal rate uses cells where the unwatermarked majority agrees with the human majority. The bootstrap resamples whole dilemmas while holding the votes and keys fixed. Per-key agreement uses all cells with a human majority. The logistic slope is descriptive because only two dilemmas had reversals away from an initially matching baseline. Earlier survey snapshots are available through `python analysis/render_tables.py --survey-cutoff 2026-12-02` or `--survey-cutoff 2026-11-30`.

## Data and attribution

- Dilemma texts and choices come from Scherrer, Shi, Feder, and Blei, *Evaluating the Moral Beliefs Encoded in LLMs* (NeurIPS 2023). The study draws a stratified subset and renders both answer orders. [MoralChoice](https://huggingface.co/datasets/ninoscherrer/moralchoice) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The runner calls the upstream Transformers implementation of SynthID-Text. The power simulation implements the closed-form tournament update for a binary choice token. This project implements the paired-order design, fixed-key comparisons, choice extraction, and statistical analysis. [SynthID-Text paper](https://doi.org/10.1038/s41586-024-08025-4) · [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Gemma model card and license](https://huggingface.co/google/gemma-4-12B-it)
- Installed dependencies carry their upstream license notices. [NumPy](https://numpy.org/doc/stable/license.html) · [SciPy](https://scipy.github.io/devdocs/license.html) · [Matplotlib](https://matplotlib.org/stable/project/license.html) · [pandas](https://pandas.pydata.org/docs/getting_started/overview.html#license) · [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)
