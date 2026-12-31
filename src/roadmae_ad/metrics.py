"""Balanced synthetic sensitivity metrics from saved per-window scores."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def read_cases(path) -> list[dict]:
    """Read the demo's explicit window/group/method/score/label CSV."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The score CSV is empty.")
    required = {"window_id", "base_patch_id", "held_out_group", "family",
                "method", "condition", "label", "score", "amplitude_mm"}
    if not required <= set(rows[0]):
        raise ValueError(f"Missing score CSV columns: {sorted(required-set(rows[0]))}")
    for row in rows:
        row["score"] = float(row["score"])
        row["label"] = int(row["label"])
        row["amplitude_mm"] = float(row["amplitude_mm"])
    return rows


def cell_metrics(cases: list[dict]) -> list[dict]:
    """Compute each held-out-group/family/method cell with matched clean bases.

    AP is sklearn's average precision, not a trapezoidal PR area. Six family
    variants of one base are repeated perturbations, not six independent road
    observations. Clean scores are repeated consistently across family cells.
    """
    grouped = defaultdict(list)
    for row in cases:
        if int(row["label"]) not in (0, 1) or not np.isfinite(float(row["score"])):
            raise ValueError("Scores must be finite and labels must be binary.")
        if row["condition"] != ("clean" if int(row["label"]) == 0 else "perturbed"):
            raise ValueError("Condition and binary label disagree.")
        key = (str(row["held_out_group"]), str(row["family"]),
               str(row["method"]), float(row["amplitude_mm"]))
        grouped[key].append(row)
    if not grouped:
        raise ValueError("No cases supplied.")
    metrics = []
    for (group, family, method, amplitude), rows in sorted(grouped.items()):
        by_base = defaultdict(dict)
        for row in rows:
            base, label = str(row["base_patch_id"]), int(row["label"])
            if label in by_base[base]:
                raise ValueError("A clean/perturbed base appears more than once in a metric cell.")
            by_base[base][label] = float(row["score"])
        if any(set(pair) != {0, 1} for pair in by_base.values()):
            raise ValueError("Each metric cell needs one clean and one perturbed case per base.")
        ids = sorted(by_base)
        clean = np.asarray([by_base[i][0] for i in ids])
        changed = np.asarray([by_base[i][1] for i in ids])
        y = np.r_[np.zeros(len(ids), dtype=int), np.ones(len(ids), dtype=int)]
        scores = np.r_[clean, changed]
        metrics.append(dict(held_out_group=group, family=family, method=method,
                            amplitude_mm=amplitude, n_bases=len(ids),
                            n_clean=len(ids), n_perturbed=len(ids),
                            AUROC=float(roc_auc_score(y, scores)),
                            AP=float(average_precision_score(y, scores)),
                            paired_wins=int((changed > clean).sum()),
                            paired_ties=int((changed == clean).sum()),
                            paired_losses=int((changed < clean).sum()),
                            paired_win_fraction=float((changed > clean).mean())))
    return metrics


def macro_metrics(cells: list[dict]) -> list[dict]:
    """Equal-cell means by method, with optional per-family summaries."""
    grouped = defaultdict(list)
    for row in cells:
        grouped[(str(row["method"]), "ALL", float(row["amplitude_mm"]))].append(row)
        grouped[(str(row["method"]), str(row["family"]), float(row["amplitude_mm"]))].append(row)
    out = []
    for (method, family, amplitude), rows in sorted(grouped.items()):
        pairs = sum(int(r["n_bases"]) for r in rows)
        wins = sum(int(r["paired_wins"]) for r in rows)
        out.append(dict(method=method, family=family, amplitude_mm=amplitude,
                        n_cells=len(rows), n_paired_comparisons=pairs,
                        mean_AUROC=float(np.mean([r["AUROC"] for r in rows])),
                        mean_AP=float(np.mean([r["AP"] for r in rows])),
                        paired_wins=wins,
                        paired_ties=sum(int(r["paired_ties"]) for r in rows),
                        pooled_paired_win_fraction=wins/pairs))
    return out


def write_csv(path, rows: list[dict]) -> None:
    """Write a non-empty table; refuse overwriting an existing file."""
    if not rows:
        raise ValueError("Cannot write an empty CSV without a defined schema.")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
