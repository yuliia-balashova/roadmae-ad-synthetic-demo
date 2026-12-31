"""Procedural local surfaces and the six reconstructed 5-mm diagnostics.

No measured points, road section identifiers, coordinate reference systems,
survey origins or road-frame transformations are used. Artificial group
labels support leave-one-group-out checks; they are not independent real
acquisitions and do not establish field transferability.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .geometry import batch_features, geometry_features, group512, qa_patch, sample_detrend

FAMILIES = (
    "A1_compact_depression", "A2_elongated_depression",
    "A3_broad_asymmetric_sag", "A4_positive_heave",
    "A5_edge_drop_rotation", "A6_compound_deformation",
)


def _rng(seed: int, key: str) -> np.random.Generator:
    """Local RNG stream independent of Python's process-randomized hash."""
    digest = hashlib.sha256(f"{int(seed)}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def make_surface(*, seed: int = 2026, patch_id: str = "SYN-G01-P0001",
                 group_index: int = 0, dense_points: int = 1024) -> np.ndarray:
    """Generate one entirely artificial dense 2 m by 4 m surface, in metres.

    A jittered grid gives local support; slopes, small quadratic curvature,
    smooth waviness and independent millimetre-scale noise vary by patch.
    Mild group-dependent noise/shape changes exercise group exclusion. There
    is no fitted generator, real acquisition template, or physical location.
    """
    if int(dense_points) != dense_points or dense_points < 512:
        raise ValueError("dense_points must be an integer >=512.")
    if int(group_index) != group_index or group_index < 0:
        raise ValueError("group_index must be a non-negative integer.")
    rng = _rng(seed, patch_id)
    side = int(np.ceil(np.sqrt(dense_points)))
    ix, iy = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    cells = rng.choice(side*side, size=dense_points, replace=False)
    s = -1 + 2*(ix.ravel()[cells] + rng.uniform(.1, .9, dense_points))/side
    n = -2 + 4*(iy.ravel()[cells] + rng.uniform(.1, .9, dense_points))/side
    group_phase = .19 * group_index
    slope_s, slope_n = rng.uniform(-.015, .015, 2)
    curvature = rng.uniform(-.0008, .0008, 3)
    phase = rng.uniform(-np.pi, np.pi, 2)
    wavelength_s = rng.uniform(1.0, 2.3)
    wavelength_n = rng.uniform(1.8, 3.8)
    amplitude = rng.uniform(.0006, .0018)
    noise = rng.uniform(.0007, .0015) * (1 + .04 * (group_index % 4))
    height = (slope_s*s + slope_n*n + curvature[0]*s*s +
              curvature[1]*s*n + curvature[2]*n*n +
              amplitude*np.sin(2*np.pi*s/wavelength_s + phase[0] + group_phase)*
              np.cos(2*np.pi*n/wavelength_n + phase[1]) +
              rng.normal(0, noise, dense_points))
    return np.c_[s, n, height]


def make_dataset(*, groups: int = 4, patches_per_group: int = 24,
                 dense_points: int = 1024, seed: int = 2026) -> dict:
    """Build clean QA-passing demonstration patches in a fixed row order.

    All patches are independently generated. For each held-out artificial
    group, train on the other groups only; inject perturbations only into
    the held-out group's clean sampled patches. Any failed clean generator
    output raises an error instead of being silently regenerated.
    """
    if int(groups) != groups or groups < 2:
        raise ValueError("groups must be an integer >=2.")
    if int(patches_per_group) != patches_per_group or patches_per_group < 2:
        raise ValueError("patches_per_group must be an integer >=2.")
    points, features, ids, group_names, qa_rows = [], [], [], [], []
    for group_index in range(groups):
        name = f"SYN-G{group_index+1:02d}"
        for patch_index in range(patches_per_group):
            patch_id = f"{name}-P{patch_index+1:04d}"
            dense = make_surface(seed=seed, patch_id=patch_id,
                                 group_index=group_index, dense_points=dense_points)
            qa = qa_patch(dense)
            if not qa["qa_pass"]:
                raise RuntimeError(f"Procedural clean patch unexpectedly failed QA: {patch_id}")
            patch = sample_detrend(dense, patch_id)
            points.append(patch)
            features.append(geometry_features(patch))
            ids.append(patch_id)
            group_names.append(name)
            qa_rows.append(dict(patch_id=patch_id, group=name, **qa))
    points = np.stack(points)
    return dict(points=points, features=np.stack(features), tokens=group512(points),
                patch_id=np.asarray(ids), group=np.asarray(group_names), qa=qa_rows,
                metadata=dict(kind="fully procedural synthetic demonstration",
                              historical_paper_reproduction=False,
                              real_clouds_used=False, absolute_coordinates_used=False,
                              seed=int(seed), groups=int(groups),
                              patches_per_group=int(patches_per_group),
                              dense_points=int(dense_points), sample_points=512,
                              footprint_m=[2.0, 4.0],
                              input_stage="local road-surface patch before model QA/sampling",
                              point_order="group then patch_id; stable within each scoring call",
                              fit_data="clean patches from other artificial groups only"))


def injection_parameters(patch_id: str, family: str, *, seed: int = 2026,
                         amplitude_mm: float = 5.0) -> dict:
    """Draw source-range diagnostic parameters using a new procedural seed."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown diagnostic family: {family}")
    if not np.isfinite(amplitude_mm) or amplitude_mm <= 0:
        raise ValueError("amplitude_mm must be positive and finite.")
    rng = _rng(seed, f"injection:{patch_id}:{family}:{float(amplitude_mm)}")
    return dict(base_patch_id=str(patch_id), family=family,
                amplitude_mm=float(amplitude_mm), x0_m=float(rng.uniform(-.5, .5)),
                y0_m=float(rng.uniform(-.8, .8)), sigma_s_m=float(rng.uniform(.18, .55)),
                sigma_n_m=float(rng.uniform(.18, .75)), angle_deg=float(rng.uniform(-20, 20)),
                edge_side=int(rng.choice([-1, 1])))


def inject(points: np.ndarray, row: dict) -> np.ndarray:
    """Apply the exact reconstructed diagnostic deformation to sampled points.

    The source formulas are retained; amplitude is generalized from the
    source's fixed 5 mm to a positive user-supplied value. Peak displacement
    is normalized over these discrete points. Coordinates and point order
    are unchanged. Do not detrend or re-gate the perturbed model input: the
    diagnostic changes only residual heights, after clean-input preparation.
    These are the reconstructed diagnostic forms, not recovered historical
    benchmark injections.
    """
    original = np.asarray(points)
    if original.shape != (512, 3) or original.dtype != np.float32:
        raise ValueError("inject expects a sampled (512,3) float32 patch.")
    if not np.isfinite(original).all():
        raise ValueError("Patch contains non-finite values.")
    if row["family"] not in FAMILIES:
        raise ValueError(f"Unknown diagnostic family: {row['family']}")
    p = original.astype(float)
    x, y = p[:, 0], p[:, 1]
    x0, y0, sx, sy, angle, edge = (float(row[k]) for k in
        ("x0_m", "y0_m", "sigma_s_m", "sigma_n_m", "angle_deg", "edge_side"))
    amplitude = float(row["amplitude_mm"])/1000
    if not np.isfinite([x0, y0, sx, sy, angle, edge, amplitude]).all():
        raise ValueError("Injection parameters must be finite.")
    if sx <= 0 or sy <= 0 or amplitude <= 0 or edge not in (-1, 1):
        raise ValueError("Positive widths/amplitude and edge_side in {-1,1} are required.")
    a = np.deg2rad(angle)
    u = np.cos(a)*(x-x0) + np.sin(a)*(y-y0)
    v = -np.sin(a)*(x-x0) + np.cos(a)*(y-y0)

    def g(s, n, shift=0.):
        return np.exp(-.5*((u/s)**2+((v-shift)/n)**2))

    family = int(row["family"][1])
    if family == 1:
        shape = -g(sx, sy)
    elif family == 2:
        shape = -g(max(3*sx, .9), min(sy, .35))
    elif family == 3:
        shape = -g(2*sx, 2*sy)*(1+.4*np.tanh(v/sy))
    elif family == 4:
        shape = g(sx, sy)
    elif family == 5:
        t = np.clip((edge*y-0.8)/1.2, 0, 1)
        shape = -t*t*(3-2*t)*np.exp(-.5*((x-x0)/max(sx, .5))**2)
    else:
        shape = -g(sx, sy)+.55*g(sx, .75*sy, shift=-edge*max(.35, 2*sy))
    peak = np.max(np.abs(shape))
    if peak <= 0:
        raise ValueError("The deformation has no support on these sampled points.")
    p[:, 2] += amplitude*shape/peak
    result = p.astype(np.float32)
    if not np.array_equal(result[:, :2], original[:, :2]):
        raise RuntimeError("Injection unexpectedly changed horizontal coordinates.")
    if abs(float(np.max(np.abs(result[:, 2]-original[:, 2])))-amplitude) > 1e-7:
        raise ValueError("Amplitude is not resolved within 1e-7 m after float32 conversion.")
    return result


def make_perturbations(points: np.ndarray, patch_ids: np.ndarray, *, seed: int = 2026,
                       amplitude_mm: float = 5.0) -> dict:
    """Return all six variants with identical base order for paired masks."""
    points, patch_ids = np.asarray(points), np.asarray(patch_ids)
    if points.ndim != 3 or points.shape[1:] != (512, 3) or len(points) != len(patch_ids):
        raise ValueError("Expected matching sampled points and patch IDs.")
    if len(points) == 0 or len(set(patch_ids.tolist())) != len(patch_ids):
        raise ValueError("Patch IDs must be non-empty and unique.")
    variants = {}
    for family in FAMILIES:
        rows = [injection_parameters(str(pid), family, seed=seed, amplitude_mm=amplitude_mm)
                for pid in patch_ids]
        changed = np.stack([inject(patch, row) for patch, row in zip(points, rows)])
        variants[family] = dict(points=changed, features=batch_features(changed),
                                tokens=group512(changed), rows=rows)
    return variants


def make_qa_examples(*, seed: int = 2026) -> dict:
    """Independent procedural QA illustrations, excluded from fitting/scoring.

    Expected outcomes are construction checks, not expert suitability labels
    or an estimate of a real false-withholding rate.
    """
    base = make_surface(seed=seed, patch_id="SYN-QA-CLEAN", dense_points=1024)
    examples = {"clean_surface": base.copy(), "insufficient_support": base[:384].copy()}
    high_mad = base.copy()
    high_mad[:, 2] += .050*np.sin(5*np.pi*high_mad[:, 0])
    examples["high_mad"] = high_mad
    wide_range = base.copy()
    rng = _rng(seed, "qa_range")
    ids = rng.permutation(len(base))
    tail = int(np.ceil(.12*len(base)))
    wide_range[ids[:tail], 2] += .09
    wide_range[ids[tail:2*tail], 2] -= .09
    examples["wide_residual_range"] = wide_range
    return {name: dict(points=points, qa=qa_patch(points)) for name, points in examples.items()}
