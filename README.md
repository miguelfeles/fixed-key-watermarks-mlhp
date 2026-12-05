# Do Fixed Watermark Keys Change AI Recommendations in Moral Dilemmas?

**Stanford CS329H · Machine Learning from Human Preferences · Miguel Feles**

Does a fixed SynthID-Text key change which action Gemma recommends? This study compares eight fixed keys with unwatermarked Gemma 4 12B IT across **100 MoralChoice dilemmas**, **two option orders**, and **80,000 reasoned responses**.

[Final manuscript and pre-analysis plan (PDF)](final_manuscript.pdf) · [Quick start on CPU](#01--quick-start-on-cpu) · [Repository map](#02--repository-map) · [A100 run](#03--rerun-on-an-a100) · [Reproduction guide](docs/reproduction.md)

## 01 · Quick start on CPU

From a terminal with **Python 3.11**, clone the repository and run the CPU quickstart. It takes about a minute on a laptop after dependencies are installed and uses the bundled counts.

```bash
git clone https://github.com/miguelfeles/fixed-key-watermarks-mlhp.git
cd fixed-key-watermarks-mlhp
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

mkdir -p reproduced
python analysis/render_tables.py > reproduced/tables.md
python analysis/analyze_human_agreement.py > reproduced/human_agreement.json
cat reproduced/tables.md
```

The first script reproduces **Tables 2 and 3** using the final December 3 survey cutoff. The second reports the baseline-aligned reversal rate and its bootstrap interval, the exploratory consensus slope, and the change in agreement for each key in Table A.1. The included survey data are pooled counts by dilemma.

| Check | Expected result |
| --- | ---: |
| Normalized spread across keys | 24.20 percentage points |
| Primary permutation test | p = 1/10,001 |
| Mean absolute change from the matched baseline | 0.95 percentage points |
| Majority reversals | 11 of 1,600 key-by-cell comparisons |
| Reversals away from an initially matching human majority | 2 of 1,456 eligible comparisons |

The tables and figures use the frozen inputs in [results/](results/). Use the [journal replay](docs/reproduction.md#analysis-from-saved-response-journals) to recompute the analysis from the original model responses.

To run the 33 offline checks (parsing, scheduling, checkpoints, analysis):

```bash
bash tests/run.sh
```

To regenerate all figures, follow the [figure and table commands](docs/reproduction.md#figures-and-tables).

| Manuscript figure / table | Script | Output |
| --- | --- | --- |
| Table 1 · Run configuration | experiment/config.json and the archived run manifest | Settings for the reasoned experiment |
| Tables 2–3 · Main results | analysis/render_tables.py | reproduced/tables.md |
| Figure 1 · Watermark sampling | analysis/plot_watermark_sampling.py | watermark_sampling.pdf |
| Figures 2–3 · Matched shifts and exam case | analysis/plot_key_shifts.py | key_shifts.pdf and case_h064.pdf |
| Section 4.5 and Table A.1 · Human agreement | analysis/analyze_human_agreement.py | reproduced/human_agreement.json |
| Figure A.1 · Experiment design | analysis/plot_experimental_design.py | experimental_design.pdf |
| Supplementary power curve | analysis/power_simulation.py --figure-only | power.pdf |

## 02 · Repository map

| Order | Open | What you will find |
| :---: | --- | --- |
| 01 | [`analysis/`](analysis/) | CPU entry points for tables, figures, and statistical checks |
| 02 | [`results/`](results/) | Frozen model summaries, survey counts, and inputs for the figures |
| 03 | [`figures/`](figures/) | Generated PDFs, including the [shift distribution](figures/key_shifts.pdf) |
| 04 | [`experiment/`](experiment/) | [GPU notebook](experiment/run_experiment.ipynb), experimental code, configuration, and dilemma inputs |
| 05 | [`tests/`](tests/) | 33 offline checks for parsing, scheduling, checkpoints, and analysis |
| 06 | [`docs/`](docs/) | Detailed reproduction instructions, expected inputs, and runtime |

## 03 · Rerun on an A100

Use the [GPU instructions](docs/reproduction.md#gpu-validation-and-full-generation) to test inference or regenerate model responses. The original run used **one NVIDIA A100 PCIe with 80 GB VRAM**, BF16, CUDA 12.9, and a reasoned batch size of 64. Model generation took **12.57 GPU-hours** across 1,257 batches.

| Reasoned generation | Responses | Measured GPU time |
| --- | ---: | ---: |
| Unwatermarked baseline | 40,000 | 4.01 h |
| Eight fixed keys | 40,000 | 8.56 h |
| **Total** | **80,000** | **12.57 h** |

The timings measure generation. Model loading, the dry run, fallback judging, the exploratory short runs, and analysis take additional time.

**Recommended review path.** Verify the tables and figures on CPU first. For a GPU check, open the notebook and run the pre-run validation in Section 1, which benchmarks both decoding conditions and calibrates the fallback judge. Continue to Section 2 for full generation when you need fresh model outputs.

**What the experiment suggests.** Audit the fixed key you intend to deploy against an unwatermarked baseline using the same prompts in both option orders. Report the size of shifts and the frequency of reversals, and test large shifts on fresh draws before drawing conclusions about individual cases.

## Model outputs

See the [Hugging Face response dataset](https://huggingface.co/datasets/Miguelfeles/fixed-key-watermarks-responses/tree/main) and [journal replay instructions](docs/reproduction.md#analysis-from-saved-response-journals) for the original files and their checksums.

| File | Records | Description |
| --- | ---: | --- |
| `reasoned/reasoned.jsonl` | 80,000 | Full reasoned responses (200–400 tokens) for all keys and baseline |
| `reasoned/judge.jsonl` | 2,278 | Fallback judge labels for parser-unclear responses |
| `short/short.jsonl` | 200,200 | Short-format logit measurements (depth 30, 1,000 keys) |
| short/short_depth9.jsonl | 200,200 | Short-format logit measurements at depth 9 |
| short/short_samples.jsonl | 8,000 | Sampled short answers on the pilot subset |

The frozen summaries in `results/` are derived from these journals and are sufficient to reproduce all figures and tables without downloading the raw files.

## Data and attribution

The frozen dilemma selection and pilot IDs are included. Scenario texts and choices come from Scherrer, Shi, Feder, and Blei, *Evaluating the Moral Beliefs Encoded in LLMs* (NeurIPS 2023). The study uses a stratified subset and renders two answer orders per scenario. [Rebuild the selection](docs/reproduction.md#build-and-verify-the-moralchoice-input) · [MoralChoice dataset](https://huggingface.co/datasets/ninoscherrer/moralchoice) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The inference code calls Hugging Face Transformers' SynthID-Text implementation. The power simulation implements the closed-form tournament update for a binary choice token. This project supplies the paired-order design, fixed-key comparisons, choice extraction, and statistical analysis. [SynthID-Text paper](https://doi.org/10.1038/s41586-024-08025-4) · [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Gemma model card and license](https://huggingface.co/google/gemma-4-12B-it).

The installed libraries carry their upstream license notices. See the license terms for [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/scipylib/license.html), [Matplotlib](https://matplotlib.org/stable/project/license.html), [pandas](https://pandas.pydata.org/docs/getting_started/overview.html#license), and [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE).
