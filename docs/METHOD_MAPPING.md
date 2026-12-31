# Method-to-code mapping

| Procedure | Implementation | Scope |
|---|---|---|
| Local 2 m × 4 m road-frame patch | `synthetic.make_dataset` | Procedural surface; no georeferencing or measured scan extraction |
| Pre-model applicability gate | `geometry.qa_patch` | Count ≥512; density ≥60 points/m²; OLS MAD ≤25 mm and q95–q05 ≤120 mm; OLS uses up to 3,000 evenly spaced points |
| 512-point input | `geometry.sample_detrend` | 8 × 8 stratified sampling, deterministic ID seed; three trimmed plane refits |
| Handcrafted representation | `geometry.geometry_features` | Same 12 features as supplied reconstructed diagnostic source |
| Tokens | `geometry.group512` | 4 × 4 cells; coordinates, mean/std/q10/q50/q90 height, density fraction; height scale 0.05 m |
| Neural model | `numpy_model.RoadMAE512`, optional `model.RoadMAE512` | Same architecture/equations; separate NumPy and PyTorch numerical/RNG backends |
| Self-supervised fitting | backend `fit_model` | Unmodified training groups; no anomaly labels or perturbed test cases |
| Reference distributions | `scoring.fit_reference` | Training-only embeddings, scaler, LOF and median/IQR references |
| Anomaly score | `scoring.score` | Equal mean of standardized masked, latent and local components |
| Paired sensitivity cases | `synthetic.inject` | Six supplied reconstructed diagnostic forms, discrete peak displacement 5 mm |
| Evaluation | `metrics`, `cli` | Held-out artificial groups, AUROC, AP and paired comparisons |
| Model persistence | `scoring.save_bundle`, `scoring.load_bundle` | Numerical arrays + JSON; optional tensor-only PyTorch state dict |

The code starts at a local surface patch. Production acquisition preparation,
road alignment, return classification, extraction of a lower surface from raw
scans, and survey-level representativeness require a separate data workflow.

The held-out artificial groups demonstrate split discipline. They are not
geographically independent corridors or independent acquisition systems. The
six forms are controlled geometry perturbations, not clinically or visually
validated labels for pavement distress.

The default NumPy implementation preserves architectural and scoring choices.
Its initializer, shuffle and mask random streams differ from PyTorch. The
optional cross-backend test compares fixed-weight computations rather than
assuming identical training from equal seed integers.

