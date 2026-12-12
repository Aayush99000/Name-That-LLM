"""Fit the TF-IDF + logistic regression model on train plus an external passage pool.

The pool (e.g. the public `crtproduction/name-that-llm-open-pool` dataset, 348k
passages from the same 18 models) multiplies the training data ~130x. One fit takes
hours, too long for the Kaggle notebook, so the fitted model is exported with
baseline.export_tfidf and the notebook only applies it.

    python fit_tfidf_pool.py --pool ntl_open_pool.parquet --out runs/tfidf-openpool \
        --oof outputs/oof_tfidf_openpool.npy

--oof copies prompt-grouped OOF predictions made the same way (train folds + pool)
into the run directory, so the blend can be tuned on them.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import baseline as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="parquet with text and model columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--oof", help="OOF predictions to copy in as oof.npy")
    ap.add_argument("--features", default="char+word")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(B.DATA_DIR / "train.csv")
    classes = sorted(train.model.unique())
    pool = pd.read_parquet(args.pool, columns=["text", "model"])
    unknown = set(pool.model) - set(classes)
    if unknown:
        raise SystemExit(f"pool labels not in train: {sorted(unknown)}")
    texts = pd.concat([train.text, pool.text], ignore_index=True)
    labels = pd.concat([train.model, pool.model], ignore_index=True)
    print(f"{len(train)} train + {len(pool)} pool passages", flush=True)

    vecs = B.make_vectorizers(args.features)
    X = sparse.hstack([v.fit_transform(texts) for v in vecs]).tocsr()
    print(f"features {X.shape} ({time.time() - t0:.0f}s)", flush=True)
    model = B.make_model("logreg").fit(X, labels)
    if list(model.classes_) != classes:
        raise SystemExit("class order differs from train")
    print(f"fitted, {model.n_iter_} iterations ({time.time() - t0:.0f}s)", flush=True)

    B.export_tfidf(out / "tfidf.npz", vecs, model)
    # The export must reproduce the fitted model before it ships.
    check = train.text.iloc[:500]
    ref = model.predict_proba(sparse.hstack([v.transform(check) for v in vecs]).tocsr())
    got, _ = B.predict_tfidf_export(out / "tfidf.npz", check)
    if np.abs(got - ref).max() > 1e-5:
        raise SystemExit(f"export differs from model: max |dp| {np.abs(got - ref).max()}")

    (out / "classes.json").write_text(json.dumps(classes))
    (out / "config.json").write_text(json.dumps({
        "kind": "tfidf_export", "features": args.features, "pool": str(args.pool),
        "n_train": len(train), "n_pool": len(pool), "model": "logreg C=20 balanced"}, indent=2))
    if args.oof:
        shutil.copy(args.oof, out / "oof.npy")
    size = (out / "tfidf.npz").stat().st_size / 1e6
    print(f"wrote {out}/tfidf.npz ({size:.0f} MB), export check ok ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
