# Narrative-Aware Word-Sense Plausibility Rating — SemEval-2026 Task 5

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.49-FFD21E)](https://huggingface.co/docs/transformers)
[![Task](https://img.shields.io/badge/SemEval--2026-Task%205-6f42c1)](https://aclanthology.org/2026.semeval-1.448/)
[![Course](https://img.shields.io/badge/Course-CS445%20NLP-2a78d6)](#team)
[![Live demo](https://img.shields.io/badge/Live%20demo-runs%20in%20your%20browser-1a7f37)](https://cemsarp.github.io/SemEval-Task-5-WSD/)

## About

How plausible is a meaning of an ambiguous word in a short story? This repository holds **Group 20's** system for
**SemEval-2026 Task 5**. It rates a candidate word sense from 1 to 5 the way human readers do, using
**DeBERTa-v3-large with LoRA**, narrative marker tokens, a **QuadPool** head and a **SemCor** word-sense pre-training
stage. It also contains the full experiment record (notebooks with outputs, run artifacts), the final course report
and a web app for trying the model: **[live demo](https://cemsarp.github.io/SemEval-Task-5-WSD/)** (the model runs
in your browser, no server) or locally with the full-precision model.

| Result | Spearman | Acc@SD | Official average |
|---|:---:|:---:|:---:|
| Dev, QuadPool + SemCor (mean of 3 seeds) | 0.763 | 0.856 | **0.810** |
| **Official test set** (locked model, scored once) | **0.712** | **0.811** | **0.761** |
| Best embedding baseline (XGBoost, dev) | 0.180 | 0.585 | 0.383 |

The test score would rank **10th of the 27 teams** on the official leaderboard (post-competition run). It is the
**best encoder-only result** there, ahead of systems built on the same or larger DeBERTa models.

---

## Contents

1. [The task](#the-task)
2. [How the system works](#how-the-system-works)
3. [What we found](#what-we-found)
4. [Try it: live demo or locally](#try-it-live-demo-or-locally)
5. [Reproduce the experiments](#reproduce-the-experiments)
6. [Repository layout](#repository-layout)
7. [Team](#team)
8. [References](#references)

---

## The task

Each AmbiStory example is a short story: three sentences of context, a sentence with an ambiguous word, and
(two times out of three) an ending that tips the story towards one meaning. The system sees the story and **one**
WordNet meaning of the word, and predicts the **average of at least five human ratings** on a 1–5 scale.

```mermaid
flowchart LR
    S["Setup<br/>context + ambiguous word"] --> E1["Story 1<br/>ending favours sense A"]
    S --> E2["Story 2<br/>ending favours sense B"]
    S --> E3["Story 3<br/>open-ended, no ending"]
    E1 --> R1["rate sense A"] & R2["rate sense B"]
    E2 --> R3["rate sense A"] & R4["rate sense B"]
    E3 --> R5["rate sense A"] & R6["rate sense B"]
```

Every setup therefore has **6 rows** (3 story versions × 2 senses). Splits: 2,280 train / 588 dev / 930 test rows.
Test words never appear in training.

**Scoring.** *Spearman's ρ* rewards getting the order right. *Acc@SD* counts a prediction as correct when it is
within the annotators' standard deviation of the human average (at least ±1). The leaderboard uses the mean of
the two, which we call the *official average*.

---

## How the system works

### Two training stages, one input format

```mermaid
flowchart LR
    subgraph S1["Stage 1 · SemCor (word-sense disambiguation)"]
        direction TB
        A1["SemCor 3.0 sentence<br/>+ WordNet 3.0 glosses"] --> A2["rewritten as a mini story<br/>[PRE] … [HOM] word [HOM] … [END]"]
        A2 --> A3["rank the gold gloss above<br/>3 wrong glosses of the same word"]
    end
    subgraph S2["Stage 2 · AmbiStory (plausibility regression)"]
        direction TB
        B1["story + one candidate sense"] --> B2["Smooth L1 + ranking loss<br/>+ story-centred loss"]
        B2 --> B3["EMA weights,<br/>early stopping on dev"]
    end
    S1 -- "same template, same sense inventory,<br/>same encoder and head" --> S2
    S2 --> O["rating 1–5"]
```

AmbiStory's candidate senses are WordNet glosses, so SemCor teaches exactly the sense inventory the task uses.
The SemCor stories are written in the same template, so nothing has to be re-learned between stages.

### The model

```mermaid
flowchart TB
    I["[CLS] [PRE] context … the [HOM] word [HOM] … [END] ending [SEP] word: gloss. Example: … [SEP]"]
    I --> D["DeBERTa-v3-large (frozen) + LoRA r=16<br/>8.1 M trainable parameters"]
    D --> C["h[CLS]<br/>whole input"]
    D --> P["h[PRE]<br/>context"]
    D --> H["mean h[HOM]<br/>the word in context"]
    D --> N["h[END]<br/>ending (falls back to CLS)"]
    C & P & H & N --> Q["concat 4 × 1024 → LayerNorm → 256-unit GELU MLP"]
    Q --> Y["plausibility rating, clipped to 1–5"]
```

The CLS control in our experiments feeds the same head with four copies of `h[CLS]`, so both heads have identical
capacity and only the information they see differs.

![Pipeline overview](report/figures/fig1_pipeline.png)

### A leak-free experiment workflow

```mermaid
flowchart LR
    D0["dry_run<br/>every cell, 12 setups"] --> D1["lr_probe<br/>check fast learning rates"]
    D1 --> D2["main<br/>QuadPool ± SemCor × 3 seeds"]
    D2 --> L{{"selection.json<br/>locked on dev"}}
    L --> T["test<br/>refit on train+dev,<br/>score test once"]
    D2 --> AB["ablation (dev only)<br/>adds CLS ± SemCor × 3 seeds"]
    T --> M{{"final_test_complete.json<br/>blocks a second test run"}}
```

All decisions (arm, number of epochs, calibration) are made on dev. The test set is touched once, by a model whose
configuration is fingerprinted and locked. Checkpoints are fingerprinted too, so interrupted or repeated stages
reload finished work instead of retraining it.

---

## What we found

### SemCor is the real gain; QuadPool helps a little

![2x2 ablation](report/figures/fig2_ablation.png)

| Contrast (dev, paired setup bootstrap) | Δ official average | 95% CI |
|---|:---:|:---:|
| SemCor stage, CLS head | **+0.042** | [+0.017, +0.066] |
| SemCor stage, QuadPool head | **+0.043** | [+0.019, +0.066] |
| QuadPool head, no SemCor | +0.013 | [−0.004, +0.031] |
| QuadPool head, with SemCor | +0.014 | [−0.005, +0.034] |

### SemCor makes training faster and more stable

Without seeing any AmbiStory data, the SemCor stage already lifts dev Spearman from about 0 to 0.47–0.49. In stage 2
the SemCor arms start near 0.60 after one epoch and peak earlier, with a smaller spread between seeds.

![Learning curves](report/figures/fig3_learning_curves.png)

### Test set and leaderboard

![Leaderboard](report/figures/fig7_leaderboard.png)

| Test (930 rows, scored once) | Value |
|---|:---:|
| Spearman / Acc@SD / official average | 0.712 / 0.811 / 0.761 |
| Spearman with / without an ending | 0.730 / 0.663 |
| Macro F1 / precision / recall (rounded to 1–5) | 0.427 / 0.494 / 0.412 |

![Test confusion matrix and PR curves](report/figures/fig5_test_classification.png)

**Lessons from the errors.**
- Open-ended stories are harder.
- Ratings of 1 are under-predicted (usually as 2).
- The worst mistakes come from topic association. In a restaurant story, *"shared some valued **tips** with the
  waiter"* gets a high score for the *money* sense, although the ending shows that advice was meant.
- Setup-mean calibration, kept from our first version, lowered test Spearman from 0.731 (raw) to 0.712.

More analysis is in the [report](report/Group20_final_report.docx) and [`docs/`](docs/).

---

## Try it: live demo or locally

**Live demo: https://cemsarp.github.io/SemEval-Task-5-WSD/**

The demo is a static page on GitHub Pages, so it costs nothing to host and has no server to overload. Exploring the
data and results works straight away. To rate your own stories, press **Download the model**: a 4-bit ONNX copy of the
final model (433 MB, [on Hugging Face](https://huggingface.co/CemSarp/sense-plausibility-onnx)) is downloaded once,
saved in the browser and run on your device with ONNX Runtime Web. It uses the GPU through **WebGPU** where available
(Chrome, Edge, recent Safari; a rating takes well under a second) and falls back to the CPU otherwise. Nothing you type
leaves the page. The 4-bit copy agrees closely with the full model (correlation 0.99 with the locked test predictions).
How it is built, how accurate and fast it is, and how to update it: **[docs/browser-demo.md](docs/browser-demo.md)**.

```mermaid
flowchart LR
    P["GitHub Pages<br/>page + saved predictions + results"] --> B["Your browser"]
    A["AmbiStory GitHub repo<br/>dev / test stories"] --> B
    H["Hugging Face<br/>4-bit ONNX model, 433 MB"] -- "on request, stored in the browser" --> B
    B --> G["ONNX Runtime Web<br/>WebGPU, or WebAssembly on the CPU"]
```

To run the **full-precision** model locally instead, use the same page with a small FastAPI backend. It runs on
Apple-silicon GPUs (MPS), on CUDA, or on the CPU.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
python -m app            # open http://127.0.0.1:8000
```

The first start downloads `microsoft/deberta-v3-large` (~0.9 GB) and the AmbiStory dev/test files. After that the
model loads in under a minute. Options: `--port`, `--device cpu|mps|cuda`, `--weights PATH`, and `--no-model` to browse
data and results only.

The app has four tabs:

| | |
|---|---|
| **Try a story.** Write a story (or pick the *bank*, *pitch* or *tips* example) and rate up to four meanings. The app shows which context or ending sentences pushed each rating up or down (leave-one-sentence-out), and **What if the ending changed?** rescores the story with other endings side by side. | **Explore the data.** Every dev/test setup with the five human ratings, the Acc@SD band and the saved predictions. A split overview plots prediction vs. human average for all rows (click a dot to open it) and shows that the model avoids extreme scores. Sort by error, filter to setups with misses, or send any story to *Try* to experiment with it. |
| ![Try a story](docs/images/app_try.jpg) | ![Explore the data](docs/images/app_explore.jpg) |
| **Experiment results.** Key findings in plain words, the 2×2 experiment, paired contrasts, learning curves, the calibration check, ended vs. open-ended stories and the official leaderboard. Hover for exact numbers. | **How it works.** The whole project on one page: the task, the marked-up input, the model, the two training stages, an interactive Acc@SD example, the test-set protocol and a glossary. |
| ![Experiment results](docs/images/app_results.jpg) | ![How it works](docs/images/app_guide.jpg) |

### Model weights

The app loads `artifacts/stage2_final_refit.pt` (65 MB: the LoRA adapters, marker embeddings and head of the locked
model, as EMA weights). Checkpoints are not stored in git. Download the file from this repository's
**Releases** page into `artifacts/`, then check that it rebuilds correctly:

```bash
python scripts/check_weights.py
```

This compares fresh predictions with the ones saved during the one-shot test run (mean difference 0.008,
correlation 0.99997 on an M-series Mac). It reports no new test metrics.

> The released model was refit on train+dev, so its live scores on **dev** stories are in-sample. The saved dev
> predictions shown in the app come from the selection runs, which never saw dev.

---

## Reproduce the experiments

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  notebooks/Group20_final_code_semcor_icf_dry_run.ipynb --output-dir executed/
```

| Stage | Notebook | Wall time (RTX A6000) |
|---|---|---:|
| Dry run | `Group20_final_code_semcor_icf_dry_run.ipynb` | 7 min |
| LR probe | `…_lr_probe.ipynb` | 36 min |
| Main | `…_main.ipynb` | 3 h 01 min |
| Test | `…_test.ipynb` | 32 min |
| Ablation | `…_ablation.ipynb` | 3 h 54 min |

The executed copies with every log and plot are in [`executed/`](executed/). The full guide, including the ICF
cluster workflow and a description of every artifact file, is in [`docs/reproducing.md`](docs/reproducing.md).
The model card is in [`docs/model-card.md`](docs/model-card.md). To rebuild the report figures from the saved
artifacts (no training, no new test predictions):

```bash
python scripts/make_report_figures.py
```

---

## Repository layout

```
.
├── notebooks/            run-ready notebooks, one per stage (identical except the STAGE line)
├── executed/             the same notebooks with all outputs from the GPU runs
├── artifacts/            main + test run: selection lock, CSV summaries, figures, dev/test predictions
├── artifacts_ablation/   dev-only 2×2 ablation: per-run, per-arm and contrast CSVs, training history
├── app/                  web app: FastAPI backend, static UI, in-browser backend (app/static/local.js)
├── scripts/              report figures, weight check, ONNX export, static-site build
├── report/               final report (.docx) and the figures it uses
├── docs/                 reproduction guide, model card, browser demo, screenshots
├── requirements.txt      notebook / scripts environment (app: app/requirements.txt)
└── data/                 downloaded on first run (git-ignored)
```

---

## Team

CS 445 Natural Language Processing, Group 20.

| Member | Main contributions |
|---|---|
| **Deniz Kandemir** | Data loading and integrity checks, exploratory data analysis, token-length audit |
| **Tulga Berke Kayhan** | First intermediate stage (WiC-TSV), error-analysis tools |
| **Cem Sarp Takım** | DeBERTa + LoRA model, narrative markers, QuadPool head and CLS control, SemCor stage, all GPU experiments |
| **Ahmet Emre Küçükatay** | Ranking and story-centred losses, setup-intact batching, training engine with EMA, checkpoint fingerprinting |
| **Mehmet Berkay Çatak** | Embedding baselines, evaluation metrics, calibration and post-hoc transform analysis, bootstrap comparison, figures |

---

## References

- Gehring, J., Meyer, S. and Roth, M. 2026. *SemEval-2026 Task 5: Rating Plausibility of Word Senses in Ambiguous
  Stories through Narrative Understanding.* SemEval-2026.
- Gehring, J. and Roth, M. 2025. *AmbiStory: A Challenging Dataset of Lexically Ambiguous Short Stories.* \*SEM 2025.
  Data: [github.com/Janosch-Gehring/ambistory](https://github.com/Janosch-Gehring/ambistory).
- Miller, G. A. et al. 1993. *A Semantic Concordance.* HLT 1993 (SemCor). Miller, G. A. 1995. *WordNet: A Lexical
  Database for English.* CACM.
- He, P., Gao, J. and Chen, W. 2023. *DeBERTaV3.* ICLR 2023. Hu, E. J. et al. 2022. *LoRA.* ICLR 2022.
- Huang, L. et al. 2019. *GlossBERT.* EMNLP-IJCNLP 2019. Barba, E. et al. 2021. *ESC.* NAACL 2021.
  Wang, H. et al. 2025. *LTRS.* COLING 2025.

The full reference list is in the report.
