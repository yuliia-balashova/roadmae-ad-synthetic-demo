"""Training-only RoadMAE score references and portable, inspectable state.

The saved references contain synthetic feature vectors, embeddings and score
arrays only. Scikit-learn objects are reconstructed from those arrays instead
of being serialized with pickle. NumPy weights use a numerical NPZ archive;
optional PyTorch weights are loaded with ``weights_only=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler


COMPONENTS = ("masked", "latent", "local")
BUNDLE_FORMAT_VERSION = 1


def _backend(model):
    if model.__class__.__module__.endswith(".numpy_model"):
        from . import numpy_model
        return "numpy", numpy_model
    if model.__class__.__module__.endswith(".model"):
        from . import model as torch_model
        return "torch", torch_model
    raise TypeError("Expected the NumPy or PyTorch RoadMAE512 implementation.")


def _features(values, expected_rows=None):
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != 12:
        raise ValueError("Geometry features must have shape (n_patches, 12).")
    if expected_rows is not None and len(result) != expected_rows:
        raise ValueError("Token and feature row counts differ.")
    if not np.isfinite(result).all():
        raise ValueError("Geometry features must contain only finite numbers.")
    return np.ascontiguousarray(result)


def robust_z(values, reference):
    """Original median/IQR standardization, with the original 1e-8 epsilon."""
    median = np.median(reference)
    iqr = np.quantile(reference, .75) - np.quantile(reference, .25)
    return (values - median) / (iqr + 1e-8)


@dataclass
class ScoringReference:
    """References fitted exclusively to the training fold."""

    train_features: np.ndarray
    train_embeddings: np.ndarray
    reconstruction_reference: np.ndarray
    latent_reference: np.ndarray
    local_reference: np.ndarray
    reconstruction_indices: np.ndarray
    scaler: RobustScaler
    lof: LocalOutlierFactor
    memory: NearestNeighbors

    def normalization_summary(self):
        """Expose the actual reference medians/IQRs, including degenerate IQRs."""
        arrays = (self.reconstruction_reference, self.latent_reference,
                  self.local_reference)
        return {
            name: {
                "count": int(len(values)),
                "median": float(np.median(values)),
                "iqr": float(np.quantile(values, .75) - np.quantile(values, .25)),
                "epsilon": 1e-8,
            }
            for name, values in zip(COMPONENTS, arrays)
        }


def _local_estimators(train_features):
    scaler = RobustScaler().fit(train_features)
    scaled = scaler.transform(train_features)
    lof = LocalOutlierFactor(
        n_neighbors=35, novelty=True, contamination=.05, n_jobs=1,
    ).fit(scaled)
    return scaler, lof, scaled


def fit_reference(model, train_tokens, train_features) -> ScoringReference:
    """Fit memory, feature scaler, LOF, and robust normalizers on training only.

    Latent training-reference distances use neighbor column 1 of an explicitly
    queried 2NN search, excluding the row's own match. Reconstruction references
    use at most 600 evenly spaced training rows, in the original order.
    """
    features = _features(train_features, len(train_tokens))
    if len(features) < 2:
        raise ValueError("At least two training examples are needed for 2NN references.")
    _, backend = _backend(model)
    embeddings = backend.emb(model, train_tokens)
    nn2 = NearestNeighbors(n_neighbors=2).fit(embeddings)
    latent = nn2.kneighbors(embeddings)[0][:, 1]
    memory = NearestNeighbors(n_neighbors=1).fit(embeddings)
    indices = np.linspace(0, len(train_tokens) - 1,
                          min(600, len(train_tokens)), dtype=int)
    reconstruction = backend.rec(model, np.asarray(train_tokens)[indices])
    scaler, lof, scaled = _local_estimators(features)
    local = -lof.decision_function(scaled)
    return ScoringReference(
        features.copy(), embeddings, reconstruction, latent, local, indices,
        scaler, lof, memory,
    )


def score(model, reference: ScoringReference, tokens, features):
    """Score held-out patches without refitting any reference or estimator.

    Input row order and call boundaries affect the reconstruction component;
    see :func:`roadmae_ad.model.rec`. Labels are never accepted by this API.
    """
    values = _features(features, len(tokens))
    _, backend = _backend(model)
    embeddings = backend.emb(model, tokens)
    latent = reference.memory.kneighbors(embeddings)[0][:, 0]
    reconstruction = backend.rec(model, tokens)
    local = -reference.lof.decision_function(reference.scaler.transform(values))
    parts = {
        "masked": robust_z(reconstruction, reference.reconstruction_reference),
        "latent": robust_z(latent, reference.latent_reference),
        "local": robust_z(local, reference.local_reference),
    }
    composite = (parts["masked"] + parts["latent"] + parts["local"]) / 3
    if not np.isfinite(composite).all():
        raise FloatingPointError("The composite score is not finite.")
    return composite, parts


def save_bundle(directory, model, reference: ScoringReference, metadata=None):
    """Save tensor weights, numerical reference arrays and readable metadata.

    Existing bundle files are never overwritten. The caller should include
    training IDs and their order, training losses, seed and epoch count in
    metadata. Files contain only caller-supplied synthetic data in the demo.
    """
    directory = Path(directory)
    backend_name, _ = _backend(model)
    weights_name = "model_weights.npz" if backend_name == "numpy" else "model_weights.pt"
    names = (weights_name, "reference_arrays.npz", "bundle.json")
    if any((directory / name).exists() for name in names):
        raise FileExistsError("A saved bundle already exists in this directory.")
    info = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "backend": backend_name,
        "implementation": "synthetic demonstration of the reconstructed diagnostic protocol",
        "architecture": {"latent_dimension": 32, "layers": 2, "heads": 4,
                         "feedforward_dimension": 64, "dropout": 0},
        "scoring": {"batch_size": 128, "mask_seeds": [101, 202, 303],
                    "mask_assignment": "row_position_with_seed_restart_per_batch",
                    "lof_neighbors_requested": 35,
                    "lof_neighbors_effective": int(reference.lof.n_neighbors_),
                    "component_weights": [1/3, 1/3, 1/3]},
        "normalization": reference.normalization_summary(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "metadata": {} if metadata is None else metadata,
    }
    if backend_name == "numpy":
        info["weight_dtype"] = str(next(iter(model.params.values())).dtype)
    else:
        import torch
        info["versions"]["torch"] = str(torch.__version__)
    json_text = json.dumps(info, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    if backend_name == "numpy":
        np.savez_compressed(directory / weights_name, **model.params)
    else:
        torch.save(model.state_dict(), directory / weights_name)
    np.savez_compressed(
        directory / names[1],
        train_features=reference.train_features,
        train_embeddings=reference.train_embeddings,
        reconstruction_reference=reference.reconstruction_reference,
        latent_reference=reference.latent_reference,
        local_reference=reference.local_reference,
        reconstruction_indices=reference.reconstruction_indices,
        scaler_center=reference.scaler.center_,
        scaler_scale=reference.scaler.scale_,
    )
    (directory / names[2]).write_text(json_text, encoding="utf-8")
    return directory


def load_bundle(directory):
    """Load tensor-only weights and rebuild estimators from numerical arrays.

    Use the recorded dependency versions for numerical reproducibility. This
    restores a fitted model and references; it does not resume the optimizer.
    """
    directory = Path(directory)
    info = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    if info.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError("Unsupported model bundle format version.")
    if info.get("backend") == "numpy":
        from .numpy_model import RoadMAE512
        dtype = np.dtype(info["weight_dtype"])
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Unsupported model parameter dtype.")
        model = RoadMAE512(dtype=dtype)
        with np.load(directory / "model_weights.npz", allow_pickle=False) as weights:
            if set(weights.files) != set(model.params):
                raise ValueError("Saved model parameter names differ from the architecture.")
            for name, value in model.params.items():
                saved = weights[name]
                if saved.shape != value.shape or not np.isfinite(saved).all():
                    raise ValueError(f"Invalid model parameter: {name}")
                value[...] = saved
    elif info.get("backend") == "torch":
        import torch
        from .model import RoadMAE512
        model = RoadMAE512()
        model.load_state_dict(torch.load(directory / "model_weights.pt",
                                        map_location="cpu", weights_only=True))
        model.eval()
    else:
        raise ValueError("Unknown model backend in saved bundle.")
    with np.load(directory / "reference_arrays.npz", allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    features = _features(arrays["train_features"])
    embeddings = arrays["train_embeddings"]
    if embeddings.shape != (len(features), 32) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid training embedding array in saved references.")
    scaler, lof, _ = _local_estimators(features)
    # Exact scaler agreement also catches accidentally paired/mismatched arrays.
    np.testing.assert_array_equal(scaler.center_, arrays["scaler_center"])
    np.testing.assert_array_equal(scaler.scale_, arrays["scaler_scale"])
    memory = NearestNeighbors(n_neighbors=1).fit(embeddings)
    reference = ScoringReference(
        features, embeddings, arrays["reconstruction_reference"],
        arrays["latent_reference"], arrays["local_reference"],
        arrays["reconstruction_indices"], scaler, lof, memory,
    )
    return model, reference, info["metadata"]


# The original shorthand is useful for source-parity checks.
rz = robust_z
