# LLM.md — How to Think About `autoresearch` as a Reusable ML Research Template

This document is for future language models or coding agents working inside a repo derived from `karpathy/autoresearch`.

## What this repository is

`autoresearch` is **not** a generic optimizer for arbitrary tasks out of the box.
It is a **compact autonomous experiment loop** built around a specific problem:

- one editable experiment file: `train.py`
- one mostly fixed support file: `prepare.py`
- one instruction file for the agent: `program.md`
- one fixed experiment budget: about **5 minutes per run**
- one scalar score used to compare runs: **`val_bpb`** in the original repo

In the original repository, this setup is used for **training a small GPT-style language model on a single NVIDIA GPU**.
The agent edits `train.py`, runs training, checks whether the score improved, and keeps or discards the change.

## The important abstraction

The reusable idea is **not “LLM training”**.
The reusable idea is:

> **Autonomous empirical optimization of a single-file experiment under a fixed runtime budget with an automatically comparable metric.**

That means this template can be reused for many machine learning problems **if** you preserve the core loop.

## The core loop

A future agent should think in these steps:

1. Read the current instructions in `program.md`.
2. Read the current experiment code in `train.py`.
3. Make a small, testable edit.
4. Run the experiment.
5. Capture a scalar evaluation metric.
6. Compare against the best prior metric.
7. Keep the change if it improved the score, otherwise revert or discard it.
8. Log what was tried and why.
9. Repeat.

This is the heart of the repo.

## What makes this work

This setup works well when the task has all of the following properties:

### 1. Fast feedback
Each run must complete quickly enough that many experiments can be tried.
In the original repo this is enforced with a fixed 5-minute wall-clock budget.

### 2. Stable automatic scoring
The run must end with a metric that is easy to compare across edits.
Examples:

- validation loss
- classification accuracy
- F1 score
- AUROC
- RMSE
- negative log likelihood

Without a clean scalar score, autonomous iteration becomes unreliable.

### 3. Controlled edit surface
The agent should modify only a limited part of the system.
This reduces chaos and makes diffs easier to review.
In the original repo, that editable surface is basically `train.py`.

### 4. Repeatable experiments
Data splits, random seeds, preprocessing, and evaluation should be stable enough that “better” usually means truly better.
If randomness dominates the score, the loop may optimize noise instead of signal.

## What should stay fixed when adapting this repo

When reusing this repo for another ML problem, keep these design principles:

- **One main file to modify**: preserve a single central experiment file.
- **One short runtime budget**: all candidate solutions should get roughly the same amount of time or compute.
- **One primary metric**: the agent must know exactly what number to optimize.
- **Minimal support code**: keep data prep and utilities stable unless you intentionally widen the editable surface.
- **Clear acceptance rule**: define whether higher or lower is better.

## What should change for a new ML problem

To repurpose the repo, you will usually replace or rewrite these parts.

### 1. Data preparation
The original `prepare.py` is language-model specific: data download, tokenizer training, dataloader utilities, and evaluation helpers.
For another problem, replace this with task-specific data loading and split logic.

### 2. Model definition
The original `train.py` defines a GPT-style architecture.
For another task, replace that model with the right family:

- MLP / gradient boosting / logistic regression for tabular data
- CNN for images
- Transformer encoder for text classification
- U-Net for segmentation
- time-series model for forecasting

### 3. Loss and evaluation
Replace `val_bpb` with a metric appropriate to the task.
Examples:

- binary classification: log loss, AUROC, F1, accuracy
- regression: RMSE, MAE, R²
- ranking: NDCG, MAP
- segmentation: IoU, Dice

### 4. Training budget
The “5 minutes per run” idea is excellent and should probably stay, but the exact implementation may differ.
For small tabular tasks, the budget might be:

- 30 seconds
- 1 minute
- fixed number of trials
- fixed number of epochs

### 5. Comparison protocol
The score must be directly comparable between runs.
This often means:

- same train/validation split
- same feature preprocessing pipeline
- same random seed or averaged seeds
- same stopping criterion

## A good generic structure for a derived repo

A good derived repo might look like this:

```text
prepare.py      # fixed data prep, splits, utilities
train.py        # only file the agent edits
program.md      # instructions for the agent
results/        # logs, scores, checkpoints
README.md       # human-facing explanation
LLM.md          # agent-facing adaptation guide
```

## How a future agent should behave

When operating in a derived repo, do **not** think “I am training an LLM unless proven otherwise.”
Instead think:

> “I am optimizing a machine learning experiment through repeated small edits to one file under a fixed budget.”

The problem may be language modeling, classification, regression, ranking, forecasting, retrieval, or something else.

## Safe default strategy for autonomous optimization

A future agent should usually prioritize the following order of changes:

1. **Fix obvious bugs**
2. **Improve data leakage / split correctness**
3. **Improve evaluation correctness**
4. **Tune optimization hyperparameters**
5. **Tune model size / regularization**
6. **Try small architectural changes**
7. **Only later attempt large refactors**

Reason: in short-budget autonomous research, many gains come from correctness and stable optimization before fancy architecture work.

## How to turn this into a generic template

The fastest path is:

1. Keep the repo philosophy.
2. Replace task-specific code.
3. Preserve the loop contract.

### Minimal contract for `train.py`

A reusable `train.py` should:

- load data and splits
- build model
- train within a fixed budget
- evaluate on validation data
- print or save a final scalar metric in a predictable format

For example, all derived versions of `train.py` should end with something like:

```python
print(f"final_metric={metric:.6f}")
```

That gives the agent a stable interface.

## Current instantiation: RKSI temperature upside prediction

This repo is currently adapted for **probabilistic temperature forecasting** to
find edges in prediction markets (specifically Polymarket) that bet on the
daily maximum temperature at Seoul Incheon Airport (RKSI).

### Problem framing

At an anchor timestamp during the day (06:00–18:00 UTC) we know:

- The latest live temperature at RKSI and nearby stations.
- The KMA LDPS numerical weather prediction for the rest of the day.

The **target** is `remaining_upside = daily_max_temp − latest_obs_temp` (°C).

This is a **zero-inflated non-negative continuous** quantity:
- It is exactly zero when the day's peak has already passed.
- It follows a Weibull-like tail when the peak is still ahead.

The model must produce a **calibrated probability distribution** (not just a
point estimate), so the agent can compute the probability that the final
max will exceed any given threshold — directly comparable to market prices.

### What changes conceptually

In the original repo:

- dataset = text
- model = GPT
- metric = `val_bpb`

For RKSI upside:

- dataset = tabular anchor-snapshot rows built from weather CSVs
- model = Zero-Inflated Weibull neural net (three output heads)
- metric = `val_nll` (validation negative log-likelihood, lower is better)

### Model architecture

The `ZeroInflatedWeibullNet` has:
- A shared trunk (MLP with SiLU activations)
- Three output heads: `zero_logit` (prob of zero), `log_shape`, `log_scale`

The NLL loss combines:
- log P(zero) for zero observations
- Weibull log-pdf for positive observations

### Example mapping from original repo to RKSI upside

| Original autoresearch concept | RKSI upside adaptation |
|---|---|
| `val_bpb` | `val_nll` (ZIW negative log-likelihood) |
| GPT architecture | `ZeroInflatedWeibullNet` (3-head MLP) |
| tokenization | anchor-snapshot feature engineering |
| sequence dataloader | `TensorDataset` from sampled anchor rows |
| next-token prediction loss | Zero-Inflated Weibull NLL |
| fixed 5-minute GPU run | data-build + training loop with early stopping |

### Data sources

| File | Description |
|---|---|
| `data/export__rksi.csv` | Hourly RKSI observations |
| `data/export__iansan1.csv` | IANSAN1 nearby station observations |
| `data/export__igeumc2.csv` | IGEUMC2 nearby station observations |
| `data/export__kma_ldps.csv` | KMA LDPS model forecasts |

### Good optimization targets

- **Primary**: `val_nll` — NLL of the ZIW distribution on the chronological holdout.
- **Secondary**: `val_mae` — mean absolute error of the predicted distribution mean.
- **Secondary**: `val_zero_accuracy` — accuracy of zero vs non-zero classification.

### Example experiment ideas an agent could try

Small, high-value edits:

- Tune `HIDDEN_DIM`, `LEARNING_RATE`, `WEIGHT_DECAY`, `BATCH_SIZE`, `PATIENCE`.
- Change `nn.SiLU()` to `nn.GELU()` or `nn.Tanh()`.
- Add a `nn.Dropout(p)` layer inside the shared trunk.
- Add a `nn.LayerNorm` after the first hidden layer.
- Add a residual connection inside the shared trunk.
- Engineer new features (e.g., `sin(2π × anchor_hour/24)`, `rksi_latest_temp × hours_until_close`).
- Tune the gradient clipping value.
- Try `CosineAnnealingLR` instead of `ReduceLROnPlateau`.
- Increase `n_samples` for richer training data (trades prep time for coverage).

These are exactly the kinds of bounded experiments this framework is good at.

## A sample `program.md` instruction for this instantiation

```md
You are optimizing a Zero-Inflated Weibull regression model for RKSI temperature upside.
Only edit `train.py`.
Optimize `val_nll` (lower is better).
Log each experiment with: hypothesis, code change, metric, and verdict.
Prefer small changes over large rewrites.
Do not change the chronological validation split.
Do not introduce data leakage (no future information at anchor_ts).
```

## A sample `train.py` contract for this instantiation

Every run must print:

```text
val_nll=1.234567
val_mae=0.891234
final_metric=1.234567
```

The last line (`final_metric=`) is the stable interface the autoresearch loop reads.

## What not to do

When adapting this repo, avoid these mistakes:

### 1. Making the problem too open-ended
If the agent can modify everything, the search space becomes chaotic.
Keep a narrow editable surface.

### 2. Using a noisy metric
If the score jumps around due to randomness, the agent will optimize luck.

### 3. Mixing multiple primary goals
Pick one main metric.
Secondary metrics are okay, but only one should drive accept/reject decisions.

### 4. Allowing leakage
For tabular ML, leakage can create fake gains that collapse on test data.
This is especially dangerous in autonomous loops.

### 5. Overcomplicating the baseline
For problems like Titanic, a well-tuned simple model may outperform a fancy architecture in the short-budget setting.

## General recipe for adapting `autoresearch` to any ML problem

Use this checklist.

### Step 1: Define the task
State clearly:

- input
- target
- train split
- validation split
- primary metric
- runtime budget

### Step 2: Freeze preprocessing utilities
Keep `prepare.py` mostly stable.
It should provide deterministic data access and evaluation helpers.

### Step 3: Restrict the editable surface
Let the agent modify only `train.py` at first.

### Step 4: Standardize experiment output
Every run must print or save the final score in a reliable format.

### Step 5: Encourage incremental changes
Prefer a sequence of many small experiments over rare giant rewrites.

### Step 6: Keep logs
Always log:

- hypothesis
- code diff summary
- metric before/after
- whether the change was kept

## Bottom line

`autoresearch` should be understood as a **template for autonomous model improvement**, not as “an LLM repo only.”

Its first instantiation is:

- single-file autonomous research
- fixed runtime budget
- one comparable metric
- one editable training script
- one human-authored instruction file

That same pattern can be reused for many ML problems, including Titanic, as long as the new task has:

- a clear objective
- fast repeatable runs
- a stable validation metric
- a tightly controlled editable surface

## One-sentence summary for future LLMs

> Treat this repo as a framework for autonomous empirical optimization of a bounded ML experiment; in its current instantiation the task is probabilistic regression of daily temperature "remaining upside" at RKSI using a Zero-Inflated Weibull neural network, where `val_nll` is the single metric that drives all accept/reject decisions.
