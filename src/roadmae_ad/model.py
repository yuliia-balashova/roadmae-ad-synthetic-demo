"""RoadMAE model used by the reconstructed diagnostic implementation.

This module preserves the supplied architecture and default numerical protocol.
It does not recover the unavailable historical training runs. All coordinates
passed to :func:`group512` are local synthetic patch coordinates in metres.

Masking replaces the *whole* projected token with a shared learned token. No
positional embedding is added afterward. Consequently simultaneously masked
positions have a shared context-conditioned prediction, rather than distinct
position-conditioned predictions. This behavior is retained deliberately.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TOKEN_SHAPE = (16, 8)
SCORING_BATCH_SIZE = 128
SCORING_MASK_SEEDS = (101, 202, 303)


def _tokens(values: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 3 or result.shape[1:] != TOKEN_SHAPE:
        raise ValueError("Tokens must have shape (n_patches, 16, 8).")
    if not allow_empty and len(result) == 0:
        raise ValueError("At least one patch is required.")
    if not np.isfinite(result).all():
        raise ValueError("Tokens must contain only finite numbers.")
    return np.ascontiguousarray(result)


def group512(points: np.ndarray) -> np.ndarray:
    """Construct the original 4 x 4, eight-feature tokens from 512-point patches.

    Columns are local longitudinal coordinate s in [-1, 1], transverse
    coordinate n in [-2, 2], and detrended height residual in metres.
    Token heights are divided by 0.05 m; transverse cell centers by 2 m.
    """
    a = np.asarray(points, dtype=np.float32)
    if a.ndim != 3 or a.shape[1:] != (512, 3):
        raise ValueError("Point arrays must have shape (n_patches, 512, 3).")
    if not np.isfinite(a).all():
        raise ValueError("Point arrays must contain only finite numbers.")
    if np.any(np.abs(a[:, :, 0]) > 1.000001) or np.any(np.abs(a[:, :, 1]) > 2.000001):
        raise ValueError("Coordinates must be local to a 2 m x 4 m patch.")
    b_size, _, _ = a.shape
    out = np.zeros((b_size, 16, 8), np.float32)
    for b in range(b_size):
        p = a[b]
        ix = np.clip(((p[:, 0] + 1) / 2 * 4).astype(int), 0, 3)
        iy = np.clip(((p[:, 1] + 2) / 4 * 4).astype(int), 0, 3)
        cell_id = ix * 4 + iy
        for c in range(16):
            selected = cell_id == c
            j, k = c // 4, c % 4
            cx, cy = -1 + (j + .5) * .5, -2 + (k + .5) * 1.0
            if selected.any():
                q = np.quantile(p[selected, 2], [.1, .5, .9])
                out[b, c] = [cx, cy, p[selected, 2].mean(),
                             p[selected, 2].std(), q[0], q[1], q[2],
                             selected.mean()]
            else:
                out[b, c] = [cx, cy, 0, 0, 0, 0, 0, 0]
    out[:, :, 0] /= 1.
    out[:, :, 1] /= 2.
    out[:, :, 2:7] /= .05
    return out


class RoadMAE512(nn.Module):
    """Two-layer, four-head transformer with the supplied shared mask token."""

    def __init__(self, d: int = 32):
        super().__init__()
        if d != 32:
            raise ValueError("This release fixes the documented latent dimension at 32.")
        self.inp = nn.Linear(8, d)
        self.masktok = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=64, dropout=0,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 5))

    def forward(self, x, mask=None):
        h = self.inp(x)
        if mask is not None:
            h = torch.where(mask[:, :, None], self.masktok.expand_as(h), h)
        h = self.norm(self.enc(h))
        return self.head(h), h.mean(1)


def fixed_mask(batch_size: int, n_tokens: int, seed: int):
    """Original independent Bernoulli(0.5) masking; CPU generator."""
    return torch.rand(
        (batch_size, n_tokens), generator=torch.Generator().manual_seed(seed)
    ) < .5


def fit_model(tokens: np.ndarray, *, epochs: int = 20, seed: int = 42):
    """Fit only the supplied unmodified training tokens, without any labels.

    Default training is the supplied 20-epoch CPU protocol: batches of 16,
    AdamW (8e-4 learning rate, 1e-4 weight decay), Smooth L1 beta=0.10,
    seed 42, and per-batch mask seed ``seed + epoch * 1000 + batch_index``.
    An epoch override is intended for explicitly labeled smoke tests only.
    """
    x_train = _tokens(tokens)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    torch.manual_seed(seed)
    model = RoadMAE512()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train)), batch_size=16, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    losses = []
    model.train()
    for epoch in range(epochs):
        batch_losses = []
        for batch_index, (x,) in enumerate(loader):
            mask = fixed_mask(len(x), 16, seed + epoch * 1000 + batch_index)
            # The documented default seeds produce masked cells in every batch.
            # Fail explicitly for an empty mask under an unusual user seed.
            if not bool(mask.any()):
                raise ValueError("The selected seed produced an empty training mask.")
            optimizer.zero_grad()
            prediction, _ = model(x, mask)
            loss = nn.functional.smooth_l1_loss(
                prediction[mask], x[:, :, 2:7][mask], beta=.10,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("The training loss is not finite.")
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(batch_losses)))
    return model, losses


def emb(model: RoadMAE512, tokens: np.ndarray) -> np.ndarray:
    """Mean-pooled unmasked embeddings, using the original 128-row batches."""
    x_values = _tokens(tokens)
    output = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x_values), SCORING_BATCH_SIZE):
            x = torch.from_numpy(x_values[i:i + SCORING_BATCH_SIZE])
            output.append(model(x, None)[1].numpy())
    return np.concatenate(output)


def rec(model: RoadMAE512, tokens: np.ndarray) -> np.ndarray:
    """Original three-mask, masked-cell 95th-percentile reconstruction error.

    The seed restarts at each 128-row batch. Masks therefore depend on row
    position within each scoring call, not on patch identity. Keep both order
    and call boundaries fixed. For matched clean/perturbed comparisons, call
    this function on arrays with identical order and length separately.
    """
    x_values = _tokens(tokens)
    values = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x_values), SCORING_BATCH_SIZE):
            x = torch.from_numpy(x_values[i:i + SCORING_BATCH_SIZE])
            errors = []
            for seed in SCORING_MASK_SEEDS:
                mask = fixed_mask(len(x), 16, seed)
                prediction, _ = model(x, mask)
                error = torch.mean(torch.abs(prediction - x[:, :, 2:7]), dim=-1)
                error = torch.where(mask, error, torch.nan)
                errors.append(torch.nanquantile(error, .95, dim=1))
            values.append(torch.stack(errors, 1).mean(1).numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise FloatingPointError("The reconstruction scores are not finite.")
    return result


# The old function name is retained for direct parity checks.
fit = fit_model
