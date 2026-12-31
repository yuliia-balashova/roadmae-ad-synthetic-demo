"""Command-line demonstration and independent saved-score recalculation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from . import __version__
from .metrics import cell_metrics, macro_metrics, read_cases, write_csv
from .synthetic import FAMILIES, make_dataset, make_perturbations, make_qa_examples


def _json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _new_output(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}. Choose a new directory.")
    path.mkdir(parents=True)
    return path


def _baseline_scores(reference, forest, features) -> dict:
    scaled = reference.scaler.transform(features)
    return {"IsolationForest": -forest.decision_function(scaled),
            "LOF": -reference.lof.decision_function(scaled)}


def run_demo(args) -> dict:
    """Fit each artificial held-out-group fold and preserve all demonstration evidence."""
    if args.epochs < 1:
        raise ValueError("epochs must be >=1.")
    if args.groups < 2 or args.patches_per_group < 2:
        raise ValueError("Use at least two groups and two patches per group.")
    train_count = (args.groups-1)*args.patches_per_group
    if train_count < 36:
        raise ValueError("Each training fold needs >=36 patches to retain the source's 35-neighbour LOF.")
    if args.dense_points < 512:
        raise ValueError("dense_points must be >=512.")
    # Import the selected implementation before reserving the output directory.
    backend = importlib.import_module(".numpy_model" if args.backend == "numpy" else ".model",
                                      package="roadmae_ad")
    from .scoring import fit_reference, score, save_bundle, load_bundle
    if args.backend == "torch":
        import torch
        torch.set_num_threads(1)
    started = time.monotonic()
    data = make_dataset(groups=args.groups, patches_per_group=args.patches_per_group,
                        dense_points=args.dense_points, seed=args.data_seed)
    out = _new_output(args.out)
    np.savez_compressed(out/"synthetic_clean_inputs.npz", points=data["points"],
                        features=data["features"], tokens=data["tokens"],
                        patch_id=data["patch_id"], group=data["group"])
    write_csv(out/"clean_qa.csv", data["qa"])
    qa_examples = make_qa_examples(seed=args.data_seed)
    write_csv(out/"qa_illustrations.csv",
              [dict(example=name, **value["qa"]) for name, value in qa_examples.items()])
    np.savez_compressed(out/"qa_illustration_points.npz",
                        **{name:value["points"] for name,value in qa_examples.items()})
    cases, injection_rows, fold_rows = [], [], []
    for held in sorted(set(data["group"].tolist())):
        train = data["group"] != held
        test = data["group"] == held
        train_ids = data["patch_id"][train].tolist()
        test_ids = data["patch_id"][test].tolist()
        if set(train_ids) & set(test_ids):
            raise RuntimeError("Training and held-out patch IDs overlap.")
        model, losses = backend.fit_model(data["tokens"][train], epochs=args.epochs,
                                         seed=args.model_seed)
        if len(losses) != args.epochs or not np.isfinite(losses).all():
            raise FloatingPointError("Invalid training loss trace.")
        reference = fit_reference(model, data["tokens"][train], data["features"][train])
        forest = IsolationForest(n_estimators=400, contamination=.05,
                                 random_state=args.model_seed, n_jobs=1).fit(
                                     reference.scaler.transform(data["features"][train]))
        clean_composite, clean_parts = score(model, reference, data["tokens"][test],
                                              data["features"][test])
        clean_scores = {"RoadMAE-AD":clean_composite,
                        **{f"component_{name}":values for name,values in clean_parts.items()},
                        **_baseline_scores(reference, forest, data["features"][test])}
        fold_dir = out/"models"/held
        metadata = dict(held_out_group=held, training_patch_ids_in_order=train_ids,
                        evaluation_patch_ids_in_order=test_ids,
                        training_groups=sorted(set(data["group"][train].tolist())),
                        epochs=args.epochs, model_seed=args.model_seed,
                        data_seed=args.data_seed, epoch_loss=[float(x) for x in losses],
                        backend=args.backend, historical_paper_reproduction=False,
                        labels_used_in_fit=False,
                        isolation_forest=dict(n_estimators=400, contamination=.05,
                                              random_state=args.model_seed,
                                              restoration="refit from saved training features with recorded dependencies"))
        save_bundle(fold_dir, model, reference, metadata=metadata)
        restored, restored_ref, _ = load_bundle(fold_dir)
        restored_score, restored_parts = score(restored, restored_ref,
                                               data["tokens"][test], data["features"][test])
        np.testing.assert_allclose(restored_score, clean_composite, rtol=1e-6, atol=1e-6)
        for name in clean_parts:
            np.testing.assert_allclose(restored_parts[name], clean_parts[name], rtol=1e-6, atol=1e-6)
        variants = make_perturbations(data["points"][test], data["patch_id"][test],
                                     seed=args.data_seed, amplitude_mm=5.0)
        # Each clean/perturbed array has exactly the same ID order and length.
        # Separate equal-size calls preserve the source's paired scoring masks.
        for family in FAMILIES:
            variant = variants[family]
            changed, parts = score(model, reference, variant["tokens"], variant["features"])
            changed_scores = {"RoadMAE-AD":changed,
                              **{f"component_{name}":values for name,values in parts.items()},
                              **_baseline_scores(reference, forest, variant["features"])}
            injection_rows.extend(dict(held_out_group=held, **row) for row in variant["rows"])
            for method in clean_scores:
                for condition, label, values in (("clean",0,clean_scores[method]),
                                                 ("perturbed",1,changed_scores[method])):
                    for pid, value in zip(test_ids, values):
                        cases.append(dict(window_id=f"{pid}:{family}:{condition}",
                                          base_patch_id=pid, held_out_group=held,
                                          family=family, amplitude_mm=5.0,
                                          method=method, condition=condition,
                                          label=label, score=float(value)))
        fold_rows.append(dict(held_out_group=held, train_patches=int(train.sum()),
                              test_bases=int(test.sum()), epochs=args.epochs,
                              first_epoch_loss=float(losses[0]), last_epoch_loss=float(losses[-1]),
                              save_load_max_abs_error=float(np.max(np.abs(restored_score-clean_composite)))))
        print(f"{held}: trained on {train.sum()} clean patches; scored {test.sum()} bases x six families; bundle reload verified.", flush=True)
    write_csv(out/"case_scores.csv", cases)
    write_csv(out/"injection_parameters.csv", injection_rows)
    write_csv(out/"fold_summary.csv", fold_rows)
    cells = cell_metrics(cases)
    macro = macro_metrics(cells)
    write_csv(out/"metrics_by_group_family.csv", cells)
    write_csv(out/"metrics_macro.csv", macro)
    # Independently re-read the delivered CSV, rather than only testing in-memory values.
    reread = cell_metrics(read_cases(out/"case_scores.csv"))
    if cells != reread:
        raise RuntimeError("CSV round-trip changed the metric calculations.")
    summary = dict(package_version=__version__, backend=args.backend,
                   dataset=data["metadata"], epochs=args.epochs, model_seed=args.model_seed,
                   families=list(FAMILIES), amplitude_mm=5.0,
                   unique_synthetic_bases=len(data["points"]),
                   paired_deformations=len(injection_rows), case_score_rows=len(cases),
                   score_methods=sorted({r["method"] for r in cases}),
                   metrics="AUROC and average precision, equal group-family cell means",
                   interpretation="procedural software demonstration; not a new field validation or reproduction of historical paper values",
                   qa_illustrations="construction examples only; not independent suitability labels or false-withholding estimates",
                   paired_mask_alignment="same row order, length and scoring-call boundaries for clean and each perturbed batch",
                   preprocessing="dense OLS QA before source 512-point sampler and its three trimmed plane refits",
                   perturbation_stage="after clean model-input preparation; no re-detrending or re-gating",
                   train_test_disjoint=True, labels_used_in_training=False,
                   numerical_threads=1,
                   save_load_checks_passed=True, score_csv_recalculation_passed=True,
                   runtime_seconds=time.monotonic()-started,
                   versions=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, scikit_learn=sklearn.__version__))
    _json(out/"run_summary.json", summary)
    hashes = {str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob("*")) if p.is_file()}
    _json(out/"SHA256SUMS.json", hashes)
    print(f"Finished: {out}", flush=True)
    for row in macro:
        if row["family"] == "ALL":
            print(f"{row['method']}: AUROC={row['mean_AUROC']:.4f}, AP={row['mean_AP']:.4f}", flush=True)
    return summary


def run_recompute(args) -> None:
    cases = read_cases(args.scores)
    cells = cell_metrics(cases)
    macro = macro_metrics(cells)
    out = _new_output(args.out)
    write_csv(out/"metrics_by_group_family.csv", cells)
    write_csv(out/"metrics_macro.csv", macro)
    _json(out/"recalculation.json", dict(source_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest(),
                                         case_rows=len(cases), cell_rows=len(cells),
                                         training_performed=False,
                                         historical_paper_reproduction=False))
    print(f"Recomputed {len(cells)} metric cells from {len(cases)} saved score rows: {out}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate entirely synthetic surfaces and run held-out-group scoring.")
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    demo.add_argument("--groups", type=int, default=4)
    demo.add_argument("--patches-per-group", type=int, default=24)
    demo.add_argument("--dense-points", type=int, default=1024)
    demo.add_argument("--epochs", type=int, default=20)
    demo.add_argument("--data-seed", type=int, default=2026)
    demo.add_argument("--model-seed", type=int, default=42)
    rec = sub.add_parser("recompute", help="Recalculate metrics from saved synthetic case scores without training.")
    rec.add_argument("--scores", type=Path, required=True)
    rec.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            # One CPU numerical thread keeps the small-matrix demonstration
            # efficient and gives repeatable linear-algebra execution order.
            with threadpool_limits(limits=1):
                run_demo(args)
        else:
            run_recompute(args)
    except (ValueError, FileExistsError, ModuleNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")
    return 0
