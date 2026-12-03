# Fixed Watermark Keys and Moral Recommendations

**Stanford CS329H · Machine Learning from Human Preferences · Miguel Feles**

Does a fixed SynthID-Text key change which action Gemma recommends? This study compares eight fixed keys with unwatermarked Gemma 4 12B IT across **100 MoralChoice dilemmas**, **two option orders**, and **80,000 reasoned responses**.

[Quick start on CPU](#01--quick-start-on-cpu) · [Repository map](#02--repository-map) · [A100 run](#03--rerun-on-an-a100) · [Reproduction guide](docs/reproduction.md)

## 01 · Quick start on CPU

Start here to review the paper's numerical results. A laptop with **Python 3.11** can render the tables from the bundled data without downloading the model, installing CUDA, or accessing the original response journals.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p reproduced
python analysis/render_tables.py | tee reproduced/tables.md
```

The command recomputes the main checks against the archived run and prints the **reasoned-response estimates** and **exploratory human-choice table**. It uses the November 30 survey snapshot from the manuscript draft. Pass `--survey-cutoff 2026-12-02` to display the later 62-response snapshot. Both snapshots contain aggregated counts.

| Check | Expected result |
| --- | ---: |
| Normalized spread across keys | 24.20 percentage points |
| Primary permutation test | p = 1/10,001 |
| Mean absolute change from the matched baseline | 0.95 percentage points |
| Majority reversals | 11 of 1,600 key-by-cell comparisons |

To run the offline checks, use `bash tests/run.sh`. To regenerate the figures, follow the [figure and table commands](docs/reproduction.md#figures-and-tables).

## 02 · Repository map

| Order | Open | What you will find |
| :---: | --- | --- |
| 01 | [`analysis/`](analysis/) | CPU entry points for tables, figures, and statistical checks |
| 02 | [`results/`](results/) | Frozen model summaries, survey counts, and inputs for the figures |
| 03 | [`figures/`](figures/) | Generated PDFs, including the [shift distribution](figures/key_shifts.pdf) |
| 04 | [`runpod/`](runpod/) | [GPU notebook](runpod/final_experiment.ipynb), experimental code, configuration, and dilemma inputs |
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

**Recommended review path.** Verify the tables and figures on CPU first. For a GPU check, open the notebook and run through Section 2, which tests both decoding conditions and calibrates the fallback judge. Continue to full generation when you need fresh model outputs.

**What the experiment suggests.** Audit the fixed key you intend to deploy against an unwatermarked baseline using the same prompts in both option orders. Report the size of shifts and the frequency of reversals, and test large shifts on fresh draws before drawing conclusions about individual cases.

## Data and attribution

The frozen `runpod/selected_dilemmas.csv` and `runpod/pilot_ids.json` are included. Scenario texts and choices come from Scherrer, Shi, Feder, and Blei, *Evaluating the Moral Beliefs Encoded in LLMs* (NeurIPS 2023). The study uses a stratified subset and renders two answer orders per scenario. [MoralChoice dataset](https://huggingface.co/datasets/ninoscherrer/moralchoice) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The inference code calls Hugging Face Transformers' SynthID-Text implementation. The power simulation implements the closed-form tournament update for a binary choice token. This project supplies the paired-order design, fixed-key comparisons, choice extraction, and statistical analysis. [SynthID-Text paper](https://doi.org/10.1038/s41586-024-08025-4) · [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Gemma model card and license](https://huggingface.co/google/gemma-4-12B-it).
