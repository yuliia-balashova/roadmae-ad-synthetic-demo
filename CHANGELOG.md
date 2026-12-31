# Changelog

## 1.0.0

- Procedural local-surface generator with artificial group identifiers.
- Dense-patch quality gates, deterministic 512-point sampling and local features.
- NumPy execution of the RoadMAE architecture and a preserved PyTorch implementation.
- Held-out-group evaluation with six paired 5-mm perturbation families.
- Training-only score references, model persistence, per-case CSVs and validation tests.

The NumPy implementation uses its own random-number stream. Neither backend is
claimed to recover historical model weights, original perturbations or field scores.

