# Experiments behind the lessons

Run by a second Claude session on 2026-12-03 (PyTorch on Apple MPS, `distilbert-base-uncased`, the repo's
`data/train.csv` and `data/test.csv`). The scripts use the notebook's recipe: lr 5e-5, batch 16, max 64 tokens, AdamW.

| File | What it measures | Used in |
|---|---|---|
| `frozen.py` → `frozen.log` | Frozen [CLS] + logistic regression (C chosen by 5-fold CV): pretrained 84.0%, random-weight body 83.7 / 78.9 / 80.9% | Lesson 3 |
| `run.py` → `run.log` | Fill-mask probes; fine-tuning from pretrained vs random weights (3 seeds × 4 passes, plus one 20-pass run), with the average loss per pass | Lesson 4 |
| `knobs.py` → `knobs.log` | One training knob changed at a time (learning rate, batch size), 3 seeds, test accuracy after every pass. Run by the teaching session | Lesson 4 |
| `evaluate.py` → `evaluate.log`, `confidences.json` | The shipped 8-bit model on the test set: precision and recall per queue, every mistake, confidence thresholds, comparison with Naïve Bayes. Run by the teaching session | Lesson 5 |

The headline results from `run.log`:

| Start from | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Pretrained weights, 4 passes | 93.1% | 94.6% | 94.6% |
| Random weights, 4 passes | 86.0% | 88.9% | 89.7% |
| Random weights, 20 passes | 91.7% | | |

The notebook's own official run reports 93.4%. Expect about ±1.5 points between seeds.
