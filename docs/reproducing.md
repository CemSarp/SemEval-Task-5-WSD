# Reproducing the experiments

All results come from the five notebooks in `notebooks/`. They are copies of one notebook and differ only in the
`STAGE = ...` line in cell 4 (and the note in cell 0). Run them in order. Every stage writes into `artifacts/`
(the ablation into `artifacts_ablation/`, the dry run into `artifacts_dry_run/`), and later stages reload finished
work instead of retraining it.

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The reported runs used torch 2.8, transformers 4.49.0, peft 0.15.2, scikit-learn 1.9.1 and NLTK 3.10.3 on one
NVIDIA RTX A6000 (48 GB), 8 CPU cores and 32 GB RAM. `transformers` and `peft` are pinned because the checkpoints
store parameters under peft's names (including the trainable marker embeddings, which need peft ≥ 0.15).

The notebooks download what they need on first use: AmbiStory from the task's GitHub repository, SemCor 3.0 and
WordNet 3.0 from NLTK's data repository (into `data/nltk_data/`), and `microsoft/deberta-v3-large` and
`sentence-transformers/all-MiniLM-L6-v2` from the Hugging Face Hub. On a GPU node without internet access,
download them once on a login node and set `HF_HUB_OFFLINE=1` for the batch job.

## Stages

| Stage | What it does | Writes | Wall time (A6000) |
|---|---|---|---|
| `dry_run` | Every cell on 12 setups per split with tiny budgets | `artifacts_dry_run/` | 7 min |
| `lr_probe` | `quad_none`, seed 42, fast learning rates (2e-4 adapters, 1e-3 head), ≤ 20 epochs | `artifacts/` | 36 min |
| `main` | Baselines; SemCor stage 1 (QuadPool); `quad_none` and `quad_semcor` × seeds 42–44; selection lock; post-hoc transform check | `artifacts/` | 3 h 01 min |
| `test` | Reloads everything, refits the winner on train+dev for the locked epochs, scores test once | `artifacts/` | 32 min |
| `ablation` | Dev only: adds `cls_none` and `cls_semcor` × 3 seeds (and CLS stage 1), reuses the QuadPool runs | `artifacts_ablation/` | 3 h 54 min |

**After the LR probe:** keep `FAST_LR = True` if raw Spearman passed 0.3 within 2–3 epochs and the best official
average is about 0.75 or better (ours: 0.35 after epoch 2, best 0.761). Otherwise set `FAST_LR = False` in cell 4 of
every later notebook (learning rate 5e-5, 35 epochs, patience 8; the main stage then takes about 7.5 h).

### Running locally

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  notebooks/Group20_final_code_semcor_icf_main.ipynb --output-dir executed/
```

`nbconvert` starts the kernel inside `notebooks/`; the first config cell then switches to the repository root,
where `data/` and `artifacts/` live. On a Mac, prefix the command with `caffeinate -i` so the machine does not sleep
during long stages.

### Running on the ICF cluster

Upload the repository (or at least `notebooks/` and `artifacts/`) to your ICF project folder and submit each notebook
as a *Notebook, batch execution* workflow on a GPU node with the environment above. Ask for about twice the wall time
in the table. Because checkpoints are fingerprinted, a stage that is interrupted can simply be resubmitted; finished
SemCor and AmbiStory runs are reloaded instead of retrained.

The ablation stage copies the existing `artifacts/*.pt` checkpoints into `artifacts_ablation/` on its first run, so
its QuadPool arms and the QuadPool SemCor stage are reused, not retrained.

## How the test set stays clean

1. Every choice (arm, number of epochs, calibration, post-hoc transform) is made on dev only.
2. The `main` stage writes `artifacts/selection.json` with a fingerprint of the full configuration.
3. The `test` stage refuses to run if the configuration changed since the lock, or if the selected calibration reads
   gold labels.
4. After scoring, it writes `artifacts/final_test_complete.json`, and a second test run is refused unless
   `allow_test_rerun=True` is set on purpose.

## Artifact files

| File | Content |
|---|---|
| `selection.json` | The locked choice: arm, best epoch (11), seeds, stage-1 checkpoint, calibration, transform, dev metrics |
| `comparison_runs.csv` | One row per stage-2 run: best epoch, raw and calibrated dev metrics, runtime |
| `comparison_arms.csv` | Seed means and standard deviations per arm |
| `comparison_contrasts.csv` | Paired setup-bootstrap deltas with 95% intervals for the four contrasts |
| `comparison_history.csv` | Dev metrics after every epoch of every run |
| `dev_predictions.jsonl` | Seed-averaged, calibrated dev predictions of the selected arm |
| `final_test_predictions.jsonl` | The one-shot test predictions of the locked refit (`{"id", "prediction"}` per line) |
| `final_test_results.csv`, `final_test_complete.json` | Test metrics and the marker that blocks a second test run |
| `figures/` | EDA, baseline, confusion-matrix, PR-curve, training-curve and error-analysis plots from the notebook |
| `stage1_semcor_{cls,quad}_s42.pt` | Best SemCor stage-1 state (git-ignored) |
| `stage2_{arm}_s{seed}.pt` | Best EMA snapshot and dev predictions of each run (git-ignored) |
| `stage2_final_refit.pt` | The final model used by the app (git-ignored) |
| `clean_trainable_state.pt` | Initial LoRA/marker/head state shared by all arms (git-ignored) |

## Rebuilding the report numbers

```bash
python scripts/make_report_figures.py    # report/figures/*.png and report/figures/tables.json
python scripts/check_weights.py          # confirms the app rebuilds the final model exactly
```

The figure script reads the CSV files, the saved predictions and the checkpoint metadata. It retrains nothing and
makes no new test predictions. The per-arm confusion matrices and stage-1 curves need the `.pt` files of the
ablation run.
