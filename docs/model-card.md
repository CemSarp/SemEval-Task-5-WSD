# Model card: QuadPool + SemCor plausibility rater

## Summary

Rates how plausible one meaning of an ambiguous word is in a short story, on the 1–5 scale of SemEval-2026 Task 5.
The input is a pair: the story with `[PRE]`, `[HOM]` and `[END]` markers, and `word: definition. Example: …`.

| | |
|---|---|
| Base model | `microsoft/deberta-v3-large` (frozen, ~434M parameters) |
| Adaptation | LoRA r = 16, α = 32, dropout 0.1 on query/key/value projections and all dense layers; 3 trainable marker embeddings |
| Head | QuadPool: concat(h[CLS], h[PRE], mean h[HOM], h[END]) → LayerNorm → 256-unit GELU MLP → rating |
| Trainable parameters | 8,138,241 |
| Checkpoint | `artifacts/stage2_final_refit.pt`, EMA weights (decay 0.998), 65 MB |
| Output | Rating clipped to [1, 5] |

## Training

1. **SemCor stage.** 12,000 SemCor 3.0 instances rendered in the AmbiStory template, each with its gold WordNet 3.0
   gloss and three other glosses of the same lemma. The loss is listwise cross-entropy plus BCE on (score − 3).
   The checkpoint at update 1,200 was kept (4-way accuracy 0.772 on 14 held-out documents).
2. **AmbiStory stage.** Train + dev (2,868 rows) for 11 epochs on a 20-epoch cosine schedule. The loss is Smooth L1
   + 0.5 × within-setup pairwise hinge + 2.5 × within-story centred Smooth L1. AdamW with learning rate 2e-4 for the
   adapters and markers and 1e-3 for the head; batches of two complete setups; bf16 autocast; seed 42.

The number of epochs and every other setting were chosen on dev with models trained on train only (3 seeds per arm).
See `artifacts/selection.json`.

## Evaluation

| Split | Spearman | Acc@SD | Official avg. | Note |
|---|---|---|---|---|
| Dev | 0.763 | 0.856 | 0.810 | mean of 3 seeds of the same recipe trained on train only |
| Test (official, 930 rows) | 0.712 | 0.811 | 0.761 | this checkpoint, scored once, setup-mean calibrated |

Test scores use setup-mean calibration: each setup's six predictions are shifted to share the global mean of all
test predictions. Without it, test Spearman was 0.731. The app shows raw (uncalibrated) scores, because calibration
needs a whole split.

## Intended use

Course project and research demo for graded word-sense plausibility in English short narratives like AmbiStory:
three context sentences, one sentence with the ambiguous word, and an optional ending.

## Limitations

- Trained on 2,868 AmbiStory rows from 478 setups. Longer texts, other genres and other languages are untested.
- Weaker on open-ended stories (test Spearman 0.663 vs. 0.730 with an ending).
- Rarely predicts very low ratings: senses everyone rejects (gold ≈ 1) are often scored around 2.
- Partly relies on topic association. For example, it gives the *money* sense of "tips" a high score in a restaurant
  story even when the ending makes clear that advice was meant.
- Dev predictions from this checkpoint are in-sample, because it was refit on train+dev.

## Citation

If you use this model or code, please cite the task and dataset papers listed in the README.
