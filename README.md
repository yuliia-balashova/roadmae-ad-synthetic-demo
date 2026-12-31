# RoadMAE-AD Synthetic Demo

Archived release: **v1.0.0**  
DOI: [10.5281/zenodo.25832354](https://doi.org/10.5281/zenodo.25832354)

Run applicability-gated, self-supervised surface-geometry screening on entirely
procedural local patches. The package demonstrates input quality checks, a
512-point representation, masked Transformer learning and three-component
anomaly scoring with held-out artificial groups.

Version **1.0.0** accompanies *Applicability-Gated Self-Supervised Machine Learning
for Pavement Geometry Screening from Mobile LiDAR*. The demonstration helps
readers inspect and reuse the computational method without access to the
original road survey.

## Install and run

Use Python 3.12. The default NumPy backend runs on a CPU without PyTorch.
From this directory on Linux or macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt .
.venv/bin/python -m roadmae_ad demo --out runs/demo
.venv/bin/python -m unittest discover -s tests -v
```

In Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt .
.\.venv\Scripts\python.exe -m roadmae_ad demo --out runs/demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default experiment uses four artificial groups, 24 unmodified patches per
group, 20 training epochs per held-out group, six evaluation perturbation
families, and a 5-mm peak displacement at the sampled points. Training uses only
unmodified patches from the other groups. Labels are used only for evaluation.
Existing output files are not overwritten. Choose a new output directory for
each run.

For a short installation check, reduce epochs explicitly:

```bash
python -m roadmae_ad demo --epochs 2 --out runs/quick_check
```

A short check is not the full 20-epoch demonstration. Every run records its
configuration. There is no required AUROC target: the generated cases illustrate
the computation, and their metrics are not evidence of field performance.

## Model and implementation

Both numerical backends implement the supplied reconstructed diagnostic model:

- 16 cells on a fixed 4 × 4 grid, with eight token features per cell;
- 32-dimensional representation, two pre-normalized Transformer encoder layers,
  four attention heads, a 64-dimensional feed-forward block and zero dropout;
- a shared mask token, final LayerNorm, mean-pooled embedding and a five-output
  reconstruction head;
- 50% independent token masking, Smooth L1 loss with beta 0.10, AdamW with
  learning rate 0.0008 and weight decay 0.0001, batch size 16 and 20 epochs;
- reconstruction error, distance to training embeddings and novelty-mode LOF
  over 12 geometric features; training-reference median/IQR normalization and
  equal component weights.

The default **NumPy backend** implements forward and backward propagation in
ordinary arrays. The optional **PyTorch backend** preserves the supplied
diagnostic implementation. Their random-number generators and numerical kernels
differ; the same integer seed does not imply matching fitted weights or scores.
The NumPy implementation is a separately tested executable demonstration, not
recovery of historical PyTorch runs.

Numerical computation and neighbour-search execution use one worker for portable
CPU runs. This execution setting does not change the model or gate definitions.

To use PyTorch in an environment where it is installed:

```bash
python -m pip install '.[torch]'
python -m roadmae_ad demo --backend torch --out runs/torch_demo
```

On PowerShell the same quoted extras syntax is accepted. PyTorch is optional;
its backend tests explicitly skip when it is absent. See
[VALIDATION.md](VALIDATION.md) for what was actually executed in this release.

## Data and outputs

The generator creates only local patch coordinates: longitudinal **s ∈ [-1,1] m**,
transverse **n ∈ [-2,2] m** and procedural heights. No LAS/LAZ files, measured
point arrays, road georeferencing, global offsets or coordinate transformations
are inputs to the public example. Group identifiers are artificial.

The run saves generated arrays and their order, gate decisions, model weights,
training-only score references, losses, per-case labelled scores, fold/family
metrics and a machine-readable run summary. The case CSV distinguishes the
base window, artificial held-out group, method, perturbation family, score and
label. The same clean base is used in all six paired comparisons; these are
repeated perturbations, not six independent road observations.

Gate stress cases demonstrate acceptance, insufficient point count, excessive
MAD and excessive residual range. They are separate from neural training and
paired perturbation scoring. A generated QA rejection is not an estimate of
the gate's false-withholding rate on a road survey.

## Reproducibility details

1. QA uses an OLS plane before sampling. The separate 512-point model-input
   detrending uses the reconstructed sampler's three trimmed plane refits.
2. The feature scaler, memory, LOF and component normalizers use training groups
   only. Latent training-reference distances exclude the row's own nearest match.
3. Reconstruction references use at most 600 evenly spaced training rows.
4. Scoring masks use seeds 101/202/303, restarting by each 128-row scoring batch.
   Their assignment depends on row position. Clean and modified calls preserve
   the same ordering and length; saved IDs/order must be retained for replay.
5. Masking replaces the full token embedding without adding a later positional
   embedding. Simultaneously masked cells therefore receive a shared
   context-conditioned prediction. The release preserves that behavior.
6. Original field-data tables and historical injection code are outside the
   reproducible scope of this artificial example. Its metrics must not replace
   historical AUROC 0.799, 0.624 or 0.760 in the manuscript.

The mapping from manuscript procedures to modules is in
[docs/METHOD_MAPPING.md](docs/METHOD_MAPPING.md). Use the pinned dependency file
for the tested numerical environment. Different library versions or hardware
can change floating-point results; inspect the saved configuration and references.

## Citation, license and publication

MIT License; author metadata are in `CITATION.cff`. No DOI or repository URL is
invented before publication. After archiving the reviewed release, cite its
actual version DOI. Author publication steps are in
[docs/PUBLICATION_RU.md](docs/PUBLICATION_RU.md).

