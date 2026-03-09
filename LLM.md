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

## Example adaptation: Titanic dataset

The Titanic problem is a good example because it is small, structured, and easy to score.
It is typically framed as:

- **input**: passenger features
- **target**: `Survived` (0 or 1)
- **task**: binary classification

### What changes conceptually

In the original repo:

- dataset = text
- model = GPT
- metric = `val_bpb`

For Titanic:

- dataset = tabular passenger data
- model = tabular classifier
- metric = validation log loss, AUROC, F1, or accuracy

### Best first version for Titanic

A strong first autonomous-research version would likely use a simple tabular baseline, not a giant neural net.
Examples:

- logistic regression
- gradient boosted trees
- small MLP
- random forest

For a repo inspired by `autoresearch`, a **small MLP** is a reasonable first choice if you want to keep the spirit of “train.py owns the model and training loop.”

### Suggested support code for Titanic in `prepare.py`

`prepare.py` could be rewritten to:

- load Titanic CSV files
- split train/validation once using a fixed seed
- impute missing values (`Age`, `Fare`, `Embarked`)
- encode categorical features (`Sex`, `Embarked`, maybe `Pclass` as categorical)
- normalize numeric columns
- expose tensors / dataloaders
- expose one validation helper that returns a metric

### Suggested editable code in `train.py`

`train.py` would then become the single file the agent edits, including:

- feature selection choices
- hidden layer width/depth
- dropout
- learning rate
- weight decay
- batch size
- number of epochs or time budget
- class weighting
- loss function details

### Good optimization target for Titanic

For Titanic, the best primary metric is often one of:

- **log loss** if you want calibrated probability quality
- **AUROC** if ranking quality matters
- **accuracy** if you want the simplest leaderboard-style metric
- **F1** if class balance or positive-class quality matters more

A good default is:

- optimize **validation log loss** or **AUROC**
- report accuracy as a secondary metric

### Example mapping from original repo to Titanic

| Original autoresearch concept | Titanic adaptation |
|---|---|
| `val_bpb` | `val_logloss` or `val_auroc` |
| GPT architecture | MLP / logistic regression / boosted trees |
| tokenization | categorical encoding + numeric preprocessing |
| sequence dataloader | tabular batch loader |
| next-token prediction loss | binary cross-entropy |
| single-GPU 5-minute run | CPU or GPU short-budget classification run |

## A sample future-agent instruction for Titanic

A future `program.md` for Titanic could say:

```md
You are optimizing a Titanic binary classification experiment.
Only edit `train.py`.
Keep runs short and comparable.
Optimize `val_logloss` (lower is better).
Log each experiment with: hypothesis, code change, metric, and verdict.
Prefer small changes over large rewrites.
Do not change the train/validation split.
Do not introduce data leakage.
```

## A sample `train.py` contract for Titanic

A derived `train.py` should ideally do this:

1. import processed train/validation data from `prepare.py`
2. define a classifier
3. train under a fixed budget
4. evaluate on validation set
5. print a stable machine-readable result

Example output:

```text
val_logloss=0.421337
val_accuracy=0.822222
```

## Example experiment ideas an agent could try on Titanic

Small, high-value edits:

- add or remove dropout
- change hidden size
- change optimizer learning rate
- add class weighting
- add feature crosses such as `FamilySize`
- encode titles from passenger names
- change missing-value imputation strategy
- try embedding layers for categorical columns
- tune batch size
- early stopping logic

These are exactly the kinds of bounded experiments this framework is good at.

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

> Treat this repo as a framework for autonomous empirical optimization of a bounded ML experiment, where the original target happens to be a small GPT trainer, but the pattern can be repurposed for tabular, vision, regression, ranking, or other machine learning tasks by replacing the model, data pipeline, and metric while preserving the loop.
