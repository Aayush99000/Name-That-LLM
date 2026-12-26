"""Merge single-fold runs (train_transformer.py --only_fold k) into one run directory.

Large models are trained one fold per job so each job fits a short GPU slot. This
combines those runs into the layout a full run would have written, which is what
ensemble.py and kaggle/stage_dataset.sh expect: fold*/ weights, oof.npy filled
for every passage, averaged test_probs.npy and recomputed metrics.json.

    python merge_folds.py --out runs/llama31-8B-lora runs/llama31-8B-lora-f{0,1,2,3,4}

Fold directories are hard-linked when source and destination share a filesystem,
otherwise copied.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from baseline import DATA_DIR

# Settings that may differ between the fold jobs without changing the model.
PER_JOB = {"only_fold", "run_name", "grad_ckpt", "num_workers", "out_root", "time_budget_min"}


def link_tree(src, dst):
    try:
        shutil.copytree(src, dst, copy_function=os.link)
    except OSError:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="merged run directory (must not exist)")
    ap.add_argument("runs", nargs="+", help="single-fold run directories")
    args = ap.parse_args()
    out, runs = Path(args.out), [Path(r) for r in args.runs]
    if out.exists():
        raise SystemExit(f"{out} already exists")

    classes = json.loads((runs[0] / "classes.json").read_text())
    config = json.loads((runs[0] / "config.json").read_text())
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train.model.map({c: i for i, c in enumerate(classes)}).to_numpy()

    oof = np.zeros((len(train), len(classes)))
    filled = np.zeros(len(train), dtype=bool)
    te_probs, histories, folds = [], {}, []
    for run in runs:
        if json.loads((run / "classes.json").read_text()) != classes:
            raise SystemExit(f"{run}: class order differs")
        cfg = json.loads((run / "config.json").read_text())
        diff = {k for k in cfg.keys() | config.keys() if cfg.get(k) != config.get(k)} - PER_JOB
        if diff:
            raise SystemExit(f"{run}: training settings differ from {runs[0]}: {sorted(diff)}")
        run_filled = np.load(run / "oof_filled.npy")
        if (filled & run_filled).any():
            raise SystemExit(f"{run}: its passages overlap an earlier run's")
        oof[run_filled] = np.load(run / "oof.npy")[run_filled]
        filled |= run_filled
        te_probs.append(np.load(run / "test_probs.npy"))
        histories.update(json.loads((run / "metrics.json").read_text())["history"])
        folds += sorted(run.glob("fold*/"))

    names = [f.name for f in folds]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate fold directories: {names}")
    if not filled.all():
        print(f"warning: {(~filled).sum()} passages have no OOF prediction (missing folds?)")

    out.mkdir(parents=True)
    for f in folds:
        link_tree(f, out / f.name)
    config.update(only_fold=-1, run_name=out.name)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "classes.json").write_text(json.dumps(classes))
    np.save(out / "oof.npy", oof)
    np.save(out / "oof_filled.npy", filled)
    np.save(out / "test_probs.npy", np.mean(te_probs, axis=0))

    pred, yd = oof[filled].argmax(1), y[filled]
    metrics = {
        "run": out.name, "n_oof": int(filled.sum()),
        "bal_acc": balanced_accuracy_score(yd, pred),
        "nll": float(-np.log(oof[filled][np.arange(filled.sum()), yd] + 1e-12).mean()),
        "per_class_recall": {c: float((pred[yd == i] == i).mean()) for i, c in enumerate(classes) if (yd == i).any()},
        "history": dict(sorted(histories.items())),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{out.name}: folds {names}, OOF balanced accuracy {metrics['bal_acc']:.4f}  "
          f"nll {metrics['nll']:.4f}  (n={metrics['n_oof']})")


if __name__ == "__main__":
    main()
