# Executed validation for v1.0.0

Checked 29 December 2026 on Linux x86_64, CPython 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0.

| Check | Observed result |
|---|---|
| Geometry source equivalence | Sampler and features matched on 8 procedural patches; tokenization matched on 96; all six injection forms matched on 24 procedural cases, bit-for-bit |
| NumPy reverse-mode gradients | Finite differences covered all 33 parameter tensors and three whole-model directions; maximum absolute discrepancy 3.71 × 10⁻⁸ in float64 |
| Public unit tests | 12 passed; 1 optional PyTorch cross-backend test skipped because PyTorch was unavailable |
| Complete default example | 4 folds, 20 epochs each, 72 clean training patches per fold, 96 unique held-out bases, 576 paired deformations |
| Case output | 6,912 labelled score rows across six scoring methods; 144 group/family/method metric cells |
| Repeatability | 21 deterministic output files matched byte-for-byte across repeated runs; elapsed-time summary/derived hash manifest excluded |
| Saved model replay | Every fold passed save/load prediction checks; maximum observed score difference 0 |
| Saved-score recomputation | Both output metric CSVs matched the original generated tables byte-for-byte |
| Input/output controls | Existing output directory, insufficient LOF training size and duplicate metric cases were rejected |
| Distribution installation | Wheel built and installed into a separate virtual environment; the full default command executed from the installed package outside the source directory |

The installation check used the environment's already installed pinned numerical
dependencies through `--system-site-packages`, because external package downloads
were unavailable. It verifies packaging/imports/execution, not a fresh download
of every dependency. GitHub Actions provides fresh dependency installation on
Linux and Windows after the repository is uploaded.

## Numerical scope

The simple procedural surfaces make the chosen 5-mm task easy. For this fixed
configuration, RoadMAE-AD has approximately 0.9999 AUROC and 0.9999 AP. These
values check the software example; they are not road-survey performance claims
and do not replace manuscript results. The configuration was retained after
observing the results rather than tuned to reproduce a paper number.

The optional PyTorch backend was source-inspected but could not be executed in
the validation environment. A supplied optional test loads identical parameter
arrays into both backends and compares forward predictions, embeddings, loss
and gradients. That test and a complete PyTorch demonstration are configured in
GitHub Actions. Their successful execution must be confirmed there before
claiming PyTorch runtime or cross-backend numerical validation.

Both implementations preserve the model equations, shared mask-token behavior,
and scoring definition. Their random streams differ. No exact equivalence to
historical fitted PyTorch models or manuscript tables is claimed.

## Inspect and repeat

The `examples/reference_numpy/` directory contains the executed reference run,
including numerical weights and labelled scores. Files are generated from
procedural surfaces only. To recalculate its metrics without fitting a model:

```bash
python -m roadmae_ad recompute --scores examples/reference_numpy/case_scores.csv --out runs/recomputed
```

Run the complete experiment in a new directory using the command in README.
Keep input order and clean/perturbed call lengths unchanged when replaying
reconstruction scores. `validation/` records the performed checks; the root
`SHA256SUMS.json` identifies the exact distributed source and example files.

