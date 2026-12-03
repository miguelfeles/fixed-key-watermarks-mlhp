# Do Fixed Watermark Keys Change AI Recommendations in Moral Dilemmas?

CS329H · Machine Learning from Human Preferences · Miguel Feles

This study compares a Gemma baseline with fixed SynthID-Text watermark keys. It evaluates 100 MoralChoice scenarios in both answer orders to distinguish shifts toward an action from shifts toward an answer letter.

## Where to start

| Folder | Contents |
| --- | --- |
| [runpod/](runpod/) | [Experiment notebook](runpod/final_experiment.ipynb), GPU runner, configuration, and frozen dilemma inputs |
| [analysis/](analysis/) | CPU scripts for statistical checks, simulations, and figure generation |
| [results/](results/) | Archived [reasoned results](results/reasoned/), [short-format follow-up](results/short/), and inputs for the figures |
| [figures/](figures/) | Generated figures |
| [tests/](tests/) | Offline tests and their pilot fixture |

## Quickstart on CPU

From this folder, run the offline tests on macOS or Linux with Python 3.11 or 3.12. The tests use the standard library and cover the generation schedule, parsing, checkpoints, and statistical calculations.

```bash
bash tests/run.sh
```

To reproduce the main statistical checks and the matched-shift figures, use Python 3.11 and the pinned CPU dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p reproduced
export MPLBACKEND=Agg
python analysis/check_key_effects.py --run results/reasoned > reproduced/key_effects_checks.json
python analysis/plot_key_shifts.py results/key_shift_vs_baseline.csv \
  --output reproduced/key_shifts.pdf --case-output reproduced/case_h064.pdf
```

The main check compares seven statistics with the archived run, including the within-cell spread of **24.20 percentage points**, primary permutation **p = 1/10,001**, and majority reversals in **11 of 1,600** comparisons.

The [reproduction guide](docs/reproduction.md) maps all figures to their scripts and explains how to rerun the analyses from response journals or generate fresh outputs on RunPod.

## Data and attribution

The frozen `runpod/selected_dilemmas.csv` and `runpod/pilot_ids.json` are included. Scenario texts and choices come from Scherrer, Shi, Feder, and Blei, *Evaluating the Moral Beliefs Encoded in LLMs* (NeurIPS 2023). The experiment uses a stratified subset and renders two answer orders per scenario. [MoralChoice dataset](https://huggingface.co/datasets/ninoscherrer/moralchoice) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The runner uses Hugging Face Transformers' implementation of SynthID-Text from Dathathri et al., *Scalable watermarking for identifying large language model outputs* (Nature, 2024). Gemma 4 12B IT provides the generator and the blinded fallback judge. The project code implements paired option orders, fixed-key comparisons, choice extraction, and statistical analysis. [SynthID-Text paper](https://doi.org/10.1038/s41586-024-08025-4) · [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Gemma model card and license](https://huggingface.co/google/gemma-4-12B-it).
