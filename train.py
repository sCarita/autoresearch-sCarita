"""
train.py — Zero-Inflated Weibull model for RKSI remaining upside.

Data pipeline imported from dataset_core.py (DO NOT reimplement here).
The model and training loop implement a Zero-Inflated Weibull regression
on the `target_remaining_rksi_upside` target.

Primary metric: val_nll (lower is better).
The autoresearch loop reads the last printed line: final_metric=X.XXXXXX
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import math
import os
import time

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Local — dataset core (DO NOT reimplement; import only)
# ---------------------------------------------------------------------------
from dataset_core import (
    DATA_DIR,
    DATASET_COLUMNS,
    DEFAULT_FORECAST_MODEL,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    ForecastSeries,
    StationSeries,
    build_dataset,
    load_all_sources,
)

# ===========================================================================
# ── SECTION 1: Training configuration  (agent edits these) ────────────────
# ===========================================================================

RANDOM_SEED    = int(os.getenv("ZIW_RANDOM_SEED",    "7"))
N_SAMPLES      = int(os.getenv("ZIW_N_SAMPLES",      "20000"))
TEST_SIZE      = float(os.getenv("ZIW_TEST_SIZE",     "0.2"))
BATCH_SIZE     = int(os.getenv("ZIW_BATCH_SIZE",      "64"))
MAX_EPOCHS     = int(os.getenv("ZIW_MAX_EPOCHS",      "500"))
PATIENCE       = int(os.getenv("ZIW_PATIENCE",        "40"))
LEARNING_RATE  = float(os.getenv("ZIW_LEARNING_RATE", "1e-3"))
WEIGHT_DECAY   = float(os.getenv("ZIW_WEIGHT_DECAY",  "1e-4"))
HIDDEN_DIM     = int(os.getenv("ZIW_HIDDEN_DIM",      "64"))
ANCHOR_START   = os.getenv("ZIW_ANCHOR_START",        "2024-01-01 00:00:00")
ANCHOR_END     = os.getenv("ZIW_ANCHOR_END",          "2026-02-28 23:59:59")
FORECAST_MODEL = os.getenv("ZIW_FORECAST_MODEL",      DEFAULT_FORECAST_MODEL)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ===========================================================================
# ── SECTION 2: Preprocessing helpers ──────────────────────────────────────
# ===========================================================================

def fit_scaler(X_raw: np.ndarray) -> dict:
    mean = X_raw.mean(axis=0)
    std  = X_raw.std(axis=0) + 1e-8
    return {"mean": mean, "std": std}


def apply_scaler(scaler: dict, X_raw: np.ndarray) -> np.ndarray:
    return ((X_raw - scaler["mean"]) / scaler["std"]).astype(np.float32)

# ===========================================================================
# ── SECTION 3: Zero-Inflated Weibull model ─────────────────────────────────
# ===========================================================================

class ZeroInflatedWeibullNet(nn.Module):
    """
    Three-headed MLP for Zero-Inflated Weibull regression.

    Heads:
        zero_logit  – log-odds of the zero-mass component
        log_shape   – log(k) Weibull shape
        log_scale   – log(λ) Weibull scale
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.zero_head  = nn.Linear(hidden_dim, 1)
        self.shape_head = nn.Linear(hidden_dim, 1)
        self.scale_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        h          = self.shared(x)
        zero_logit = self.zero_head(h).squeeze(-1)
        shape      = torch.exp(self.shape_head(h).squeeze(-1)).clamp(1e-4, 50.0)
        scale      = torch.exp(self.scale_head(h).squeeze(-1)).clamp(1e-4, 1e4)
        return zero_logit, shape, scale

# ===========================================================================
# ── SECTION 4: Loss and evaluation ────────────────────────────────────────
# ===========================================================================

def zero_inflated_weibull_nll(
    zero_logit: torch.Tensor,
    shape: torch.Tensor,
    scale: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean negative log-likelihood of the Zero-Inflated Weibull distribution."""
    pi        = torch.sigmoid(zero_logit)
    zero_mask = y == 0.0

    log_p_zero = torch.log(pi.clamp(min=eps))

    y_safe = y.clamp(min=eps)
    log_pdf_weibull = (
        torch.log(shape.clamp(min=eps))
        - torch.log(scale.clamp(min=eps))
        + (shape - 1.0) * (torch.log(y_safe) - torch.log(scale.clamp(min=eps)))
        - (y_safe / scale.clamp(min=eps)) ** shape
    )
    log_p_nonzero = torch.log((1.0 - pi).clamp(min=eps)) + log_pdf_weibull

    log_likelihood = torch.where(zero_mask, log_p_zero, log_p_nonzero)
    return -log_likelihood.mean()


def zero_inflated_weibull_mean(
    zero_logit: torch.Tensor,
    shape: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """E[Y] = (1 − π) · λ · Γ(1 + 1/k)"""
    pi         = torch.sigmoid(zero_logit)
    gamma_term = torch.exp(torch.lgamma(1.0 + 1.0 / shape.clamp(min=1e-4)))
    return (1.0 - pi) * scale * gamma_term


@torch.no_grad()
def evaluate_nll(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    zero_logit, shape, scale = model(X_t)
    return zero_inflated_weibull_nll(zero_logit, shape, scale, y_t).item()


@torch.no_grad()
def evaluate_metrics(model: nn.Module, X: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    zero_logit, shape, scale = model(X_t)
    nll  = zero_inflated_weibull_nll(zero_logit, shape, scale, y_t).item()
    pred = zero_inflated_weibull_mean(zero_logit, shape, scale).cpu().numpy()
    mae  = float(np.abs(pred - y).mean())
    zero_acc = float(((pred < 0.5) == (y == 0.0)).mean())
    return {"nll": nll, "mae": mae, "zero_accuracy": zero_acc}


def baseline_nll(y_train: np.ndarray, y_val: np.ndarray) -> float:
    """Global-fit ZIW baseline: fit train, evaluate val NLL."""
    zero_rate = float(np.mean(y_train == 0.0))
    nonzero   = y_train[y_train > 0.0]
    if len(nonzero) < 2:
        return float("inf")
    log_y = np.log(nonzero + 1e-8)
    shape = max(1e-4, math.pi / (math.sqrt(6) * (log_y.std() + 1e-8)))
    scale = nonzero.mean() / (math.gamma(1.0 + 1.0 / (shape + 1e-8)) + 1e-8)

    y_val_t   = torch.tensor(y_val, dtype=torch.float32)
    pi_t      = torch.full_like(y_val_t, zero_rate)
    shape_t   = torch.full_like(y_val_t, shape)
    scale_t   = torch.full_like(y_val_t, scale)
    zero_logit = torch.logit(pi_t.clamp(1e-6, 1 - 1e-6))
    return zero_inflated_weibull_nll(zero_logit, shape_t, scale_t, y_val_t).item()

# ===========================================================================
# ── SECTION 5: Training loop ───────────────────────────────────────────────
# ===========================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> list[dict]:
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=PATIENCE // 2, factor=0.5, min_lr=1e-6
    )

    best_val_nll = float("inf")
    best_state   = None
    no_improve   = 0
    history      = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            zero_logit, shape, scale = model(X_b)
            loss = zero_inflated_weibull_nll(zero_logit, shape, scale, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        train_nll = epoch_loss / max(n_batches, 1)
        val_nll   = evaluate_nll(model, X_val, y_val)
        scheduler.step(val_nll)

        history.append({"epoch": epoch, "train_nll": train_nll, "val_nll": val_nll})

        if val_nll < best_val_nll - 1e-6:
            best_val_nll = val_nll
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve += 1

        if epoch % 20 == 0 or epoch == MAX_EPOCHS:
            print(
                f"Epoch {epoch:04d} | train_nll={train_nll:.4f} | "
                f"val_nll={val_nll:.4f} | best={best_val_nll:.4f}"
            )

        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history

# ===========================================================================
# ── SECTION 6: Main entry point ────────────────────────────────────────────
# ===========================================================================

def train():
    print(f"Using device: {DEVICE}")
    print(f"Loading data from: {DATA_DIR}")

    # -- Load sources --------------------------------------------------------
    print("Loading station and forecast series…")
    iansan1_series, rksi_series, igeumc2_series, forecast_series = load_all_sources(
        forecast_model=FORECAST_MODEL
    )

    # -- Build dataset -------------------------------------------------------
    t_prep = time.time()
    print(f"Building dataset ({N_SAMPLES} samples, this takes ~30–90s)…")
    df, rejection_counts = build_dataset(
        n_samples=N_SAMPLES,
        random_seed=RANDOM_SEED,
        anchor_start=ANCHOR_START,
        anchor_end=ANCHOR_END,
        rksi=rksi_series,
        iansan1=iansan1_series,
        igeumc2=igeumc2_series,
        forecast_series=forecast_series,
    )
    print(f"Dataset built: {len(df)} rows in {time.time() - t_prep:.1f}s")
    print(f"Rejection summary: {dict(rejection_counts)}")
    zero_rate = float((df[TARGET_COLUMN] == 0.0).mean())
    print(f"Zero rate (upside == 0): {zero_rate:.3f}")

    # -- Chronological split -------------------------------------------------
    df = df.sort_values("anchor_ts").reset_index(drop=True)
    split_idx   = max(1, int((1.0 - TEST_SIZE) * len(df)))
    X_raw_train = df[FEATURE_COLUMNS].iloc[:split_idx].to_numpy(dtype=np.float32)
    X_raw_val   = df[FEATURE_COLUMNS].iloc[split_idx:].to_numpy(dtype=np.float32)
    y_train     = df[TARGET_COLUMN].iloc[:split_idx].to_numpy(dtype=np.float32)
    y_val       = df[TARGET_COLUMN].iloc[split_idx:].to_numpy(dtype=np.float32)

    scaler  = fit_scaler(X_raw_train)
    X_train = apply_scaler(scaler, X_raw_train)
    X_val   = apply_scaler(scaler, X_raw_val)

    print(f"Train: {len(X_train)} rows | Val: {len(X_val)} rows")

    # -- DataLoader ----------------------------------------------------------
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # -- Baseline ------------------------------------------------------------
    base_nll = baseline_nll(y_train, y_val)
    print(f"Baseline ZIW val_nll: {base_nll:.4f}")

    # -- Model ---------------------------------------------------------------
    model = ZeroInflatedWeibullNet(
        input_dim=len(FEATURE_COLUMNS), hidden_dim=HIDDEN_DIM
    ).to(DEVICE)

    # -- Train ---------------------------------------------------------------
    t_start = time.time()
    train_model(model, train_loader, X_train, y_train, X_val, y_val)
    t_end = time.time()

    # -- Evaluate ------------------------------------------------------------
    final_train = evaluate_metrics(model, X_train, y_train)
    final_val   = evaluate_metrics(model, X_val,   y_val)
    
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        peak_vram_mb = torch.mps.driver_allocated_memory() / 1024 / 1024
    else:
        peak_vram_mb = 0.0
        
    num_params_M = sum(p.numel() for p in model.parameters()) / 1e6

    print("-" * 50)
    print(f"val_nll:          {final_val['nll']:.6f}")
    print(f"val_mae:          {final_val['mae']:.6f}")
    print(f"val_zero_acc:     {final_val['zero_accuracy']:.6f}")
    print(f"train_nll:        {final_train['nll']:.6f}")
    print(f"baseline_val_nll: {base_nll:.6f}")
    print(f"training_seconds: {(t_end - t_start):.2f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_params_M:     {num_params_M:.3f}")
    # Stable interface for the autoresearch loop (lower is better):
    print(f"final_metric={final_val['nll']:.6f}")


if __name__ == "__main__":
    train()
