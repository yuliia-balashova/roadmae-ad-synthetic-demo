"""Local surface QA and the reconstructed diagnostic input representation.

Input columns are local longitudinal s in [-1, 1], transverse n in [-2, 2],
and height in metres. The demo starts from a procedural road-surface patch;
it does not implement georeferencing, raw-return classification or extraction
of a road surface from a LAS/LAZ acquisition.

QA fits an ordinary least-squares plane before the 512-point sampler. The
separate model-input sampler uses the supplied reconstructed implementation's
three trimmed plane refits. This distinction is intentional.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.stats import kurtosis, skew

FEATURE_NAMES = (
    "rms_about_median", "iqr", "mad", "q95_minus_q05", "skew",
    "excess_kurtosis", "slope_s_quadratic", "slope_n_quadratic",
    "hessian_eig_min", "hessian_eig_max", "q90_plus_q10_minus_2median",
    "mean_abs_dev_about_median",
)


def _points(points: np.ndarray, *, minimum: int = 1) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < minimum:
        raise ValueError(f"Expected an (N, 3) local patch with N >= {minimum}.")
    if not np.isfinite(p).all():
        raise ValueError("Local patch contains a non-finite value.")
    if np.any(np.abs(p[:, :2]) > np.array([1.0, 2.0])):
        raise ValueError("Expected local s/n coordinates within a 2 m by 4 m patch.")
    return p


def qa_patch(points: np.ndarray) -> dict:
    """Apply the source pre-model gate to one dense local surface patch.

    Point count/density use all supplied points. As in the supplied protocol,
    the OLS plane uses all points up to 3,000, otherwise 3,000 evenly spaced
    input-row indices. This preserves the source's row-order dependence for
    large patches. The 512-point eligibility requirement implies >=64 points
    per square metre for the nominal 8 m2 footprint, making density >=60
    redundant among eligible full-size patches.
    """
    p = _points(points)
    count = len(p)
    base = dict(point_count=count, density_m2=count / 8.0,
                eligible=count >= 512, qa_pass=False, mad_mm=None,
                range_mm=None, rms_mm=None, qa_fit_point_count=0)
    if count < 512:
        base["reason"] = "insufficient_point_count"
        return base
    q = p if count <= 3000 else p[np.linspace(0, count - 1, 3000, dtype=int)]
    a = np.c_[np.ones(len(q)), q[:, 0], q[:, 1]]
    residual = q[:, 2] - a @ np.linalg.lstsq(a, q[:, 2], rcond=None)[0]
    mad = float(np.median(np.abs(residual - np.median(residual))))
    span = float(np.ptp(np.quantile(residual, [.05, .95])))
    passed = count / 8.0 >= 60 and mad <= .025 and span <= .12
    failures = []
    if count / 8.0 < 60:
        failures.append("density")
    if mad > .025:
        failures.append("mad")
    if span > .12:
        failures.append("range")
    base.update(qa_pass=bool(passed), mad_mm=1000 * mad,
                range_mm=1000 * span,
                rms_mm=1000 * float(np.sqrt(np.mean(residual**2))),
                qa_fit_point_count=len(q), reason="pass" if passed else "+".join(failures))
    return base


def sample_detrend(points: np.ndarray, patch_id: str) -> np.ndarray:
    """Return 512 float32 points using the reconstructed diagnostic sampler.

    SHA-256's first eight hexadecimal digits define the local RNG seed. This
    is the supplied reconstructed sampler's convention, not the different
    little-endian seed convention in the original Finland helper.
    """
    x, y, z = _points(points, minimum=512).T
    if not isinstance(patch_id, str) or not patch_id:
        raise ValueError("patch_id must be a non-empty string.")
    rng = np.random.default_rng(int(hashlib.sha256(patch_id.encode()).hexdigest()[:8], 16))
    bx = np.clip(((x + 1) / 2 * 8).astype(int), 0, 7)
    by = np.clip(((y + 2) / 4 * 8).astype(int), 0, 7)
    cells = bx * 8 + by
    picked = []
    for cell in range(64):
        ids = np.flatnonzero(cells == cell)
        if ids.size:
            picked.extend(rng.choice(ids, min(8, ids.size), replace=False))
    picked = np.asarray(picked, dtype=int)
    if picked.size < 512:
        pool = np.setdiff1d(np.arange(len(z)), picked, assume_unique=True)
        picked = np.r_[picked, rng.choice(pool, 512 - picked.size, replace=False)]
    x, y, z = x[picked], y[picked], z[picked]
    a = np.c_[np.ones(512), x, y]
    keep = np.ones(512, dtype=bool)
    coef = np.linalg.lstsq(a, z, rcond=None)[0]
    for _ in range(3):
        residual = z - a @ coef
        med = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - med)) + 1e-9
        keep = np.abs(residual - med) <= 4.5 * 1.4826 * mad
        if keep.sum() < 100:
            break
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
    return np.c_[x, y, z - a @ coef].astype(np.float32)


def geometry_features(points: np.ndarray) -> np.ndarray:
    """The source's 12 geometric features, in FEATURE_NAMES order.

    Heights and local distances are in metres. Perfectly constant residuals
    make sample skew/kurtosis undefined; such degenerate input is reported as
    an error rather than silently changing the source feature definition.
    """
    p = _points(points, minimum=4)
    x, y, z = p.T
    med = np.median(z)
    q = np.quantile(z, [.05, .10, .25, .75, .90, .95])
    a = np.c_[np.ones(len(x)), x, y, x*x, x*y, y*y]
    b = np.linalg.lstsq(a, z, rcond=None)[0]
    eig = np.linalg.eigvalsh([[2*b[3], b[4]], [b[4], 2*b[5]]])
    result = np.array([np.sqrt(np.mean((z-med)**2)), q[3]-q[2],
                       np.median(np.abs(z-med)), q[5]-q[0], skew(z, bias=False),
                       kurtosis(z, bias=False), b[1], b[2], *eig,
                       q[4]+q[1]-2*med, np.mean(np.abs(z-med))], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Undefined geometry features (for example constant residual heights).")
    return result


def batch_features(points: np.ndarray) -> np.ndarray:
    """Compute the 12-feature representation for a non-empty patch batch."""
    p = np.asarray(points)
    if p.ndim != 3 or len(p) == 0 or p.shape[2] != 3:
        raise ValueError("Expected a non-empty (B, N, 3) patch batch.")
    return np.stack([geometry_features(patch) for patch in p])


def group512(points: np.ndarray) -> np.ndarray:
    """Tokenize 512-point patches into the exact source 16 by 8 encoding."""
    a = np.asarray(points, dtype=np.float32)
    if a.ndim != 3 or a.shape[1:] != (512, 3) or len(a) == 0:
        raise ValueError("Expected a non-empty (B, 512, 3) float point batch.")
    if not np.isfinite(a).all() or np.any(np.abs(a[:, :, :2]) > [1., 2.]):
        raise ValueError("Invalid local 512-point coordinates.")
    out = np.zeros((len(a), 16, 8), np.float32)
    for b in range(len(a)):
        p = a[b]
        ix = np.clip(((p[:, 0]+1)/2*4).astype(int), 0, 3)
        iy = np.clip(((p[:, 1]+2)/4*4).astype(int), 0, 3)
        cid = ix*4+iy
        for c in range(16):
            mask = cid == c
            j, k = c//4, c%4
            cx, cy = -1+(j+.5)*.5, -2+(k+.5)*1.0
            if mask.any():
                q = np.quantile(p[mask, 2], [.1, .5, .9])
                out[b, c] = [cx, cy, p[mask, 2].mean(), p[mask, 2].std(),
                             q[0], q[1], q[2], mask.mean()]
            else:
                out[b, c] = [cx, cy, 0, 0, 0, 0, 0, 0]
    out[:, :, 0] /= 1.
    out[:, :, 1] /= 2.
    out[:, :, 2:7] /= .05
    return out
