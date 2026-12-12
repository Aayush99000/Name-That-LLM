# %% [markdown]
# # Name That LLM: TF-IDF + LLM LoRA blend (offline inference)
#
# Needs two inputs attached:
# * the `name-that-llm` competition data;
# * the `name-that-llm-models` dataset made by `kaggle/stage_dataset.sh`. It holds
#   `blend.json` (components and weights), `code/` (baseline.py, ensemble.py,
#   grouping.py, train_transformer.py), one folder per transformer run with `fold*/` models
#   (full checkpoints, or LoRA adapters + head, applied without peft to a base
#   loaded once per run; a base too big for one T4 is split across both), `base/` (base weights
#   for LoRA runs), and `wheels/` (a pinned transformers, used only if Kaggle's copy is older than v5).
#   A TF-IDF run fitted offline on train plus an external passage pool ships as
#   `<run>/tfidf.npz` (fit_tfidf_pool.py) and is only applied here.
#
# The TF-IDF model is refit on the full train set here; transformer folds are only
# run for inference. Weights were chosen on prompt-grouped out-of-fold predictions.
# Optional prompt grouping (grouping.py) is off by default: it helped on train OOF
# but lowered the public score; set "group_assign": true in blend.json to enable.

# %%
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def find_models_dir():
    if os.environ.get("NTL_MODELS_DIR"):
        return Path(os.environ["NTL_MODELS_DIR"])
    hits = sorted(Path("/kaggle/input").glob("**/blend.json"))
    if not hits:
        raise FileNotFoundError("blend.json not found: attach the name-that-llm-models dataset")
    return hits[0].parent


def find_one(pattern):
    """Kaggle unpacks uploaded sub-folders itself, sometimes one level deeper; search, don't assume."""
    hits = sorted(MODELS.glob(f"**/{pattern}"), key=lambda p: len(p.parts))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {MODELS}")
    return hits[0]


MODELS = find_models_dir()
OUT = Path(os.environ.get("NTL_OUT", "/kaggle/working" if Path("/kaggle/working").exists() else "."))
print("models dataset:", MODELS)

# Fold models were saved by transformers v5; install the pinned wheel offline only if needed.
tf_version = importlib.metadata.version("transformers")
print("transformers", tf_version)
if int(tf_version.split(".")[0]) < 5:
    wheels = find_one("transformers-*.whl").parent
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                    "--find-links", str(wheels), "transformers==5.24.1"], check=True)
    print("installed transformers", importlib.metadata.version("transformers"))

# %%
import numpy as np
import pandas as pd

sys.path.insert(0, str(find_one("ensemble.py").parent))
import baseline as B  # noqa: E402
import ensemble as E  # noqa: E402
import grouping as G  # noqa: E402

cfg = json.loads((MODELS / "blend.json").read_text())
if os.environ.get("NTL_BLEND"):  # e.g. a CPU-only notebook that runs a subset of the dataset's models
    cfg = json.loads(os.environ["NTL_BLEND"])
print("blend:", dict(zip(cfg["runs"], cfg["weights"])), "| OOF balanced accuracy", cfg.get("oof_bal_acc"))

train = pd.read_csv(B.DATA_DIR / "train.csv")
test = pd.read_csv(B.DATA_DIR / "test.csv")
classes = np.array(sorted(train.model.unique()))
print(f"train {len(train)}  test {len(test)}  classes {len(classes)}")

# %%
def lora_base(run_cfg):
    """LoRA folds hold adapters only: their base weights ship in base/<model name>/."""
    if not run_cfg.get("lora"):
        return None
    return find_one(f"base/{run_cfg['model'].split('/')[-1]}/config.json").parent


def tfidf_export(name):
    """A run fitted offline (fit_tfidf_pool.py) ships as <name>/tfidf.npz instead of fold models."""
    hits = sorted(MODELS.glob(f"**/{name}/tfidf.npz"), key=lambda p: len(p.parts))
    return hits[0] if hits else None


probs = {}
if "tfidf" in cfg["runs"]:  # refit on train here: takes about a minute
    t0 = time.time()
    Xtr, Xte = B.build_features("char+word", train.text, test.text)
    lr = B.make_model("logreg").fit(Xtr, train.model)
    assert list(lr.classes_) == list(classes)
    probs["tfidf"] = lr.predict_proba(Xte)
    print(f"tfidf done ({time.time() - t0:.0f}s)")
for name in cfg["runs"]:
    path = tfidf_export(name) if name != "tfidf" else None
    if path:
        t0 = time.time()
        probs[name], export_classes = B.predict_tfidf_export(path, test.text)
        if export_classes != list(classes):
            raise ValueError(f"{name}: class order differs from train")
        print(f"{name} done from {path.name} ({time.time() - t0:.0f}s)")

# %%
# Interactive run only (test.csv has 3 rows there): also score each LoRA run's fold 0
# on its held-out training passages with this GPU and dtype (T4s run fp16; training
# used bf16) and compare with the training score. Reuses the loaded base model.
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

import shutil
import tempfile

print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
      f"| RAM {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.0f}GB"
      f" | {shutil.disk_usage(tempfile.gettempdir()).free / 1e9:.0f}GB free in {tempfile.gettempdir()}")
self_check = len(test) < 100
if self_check:
    y = train.model.map({c: i for i, c in enumerate(classes)}).to_numpy()
    _, va = next(GroupKFold(n_splits=5).split(train, y, train.prompt_id))

for name in cfg["runs"]:
    if name in probs:
        continue
    run = find_one(f"{name}/classes.json").parent
    if not any(run.glob("fold*/config.json")) and not any(run.glob("fold*/adapter_config.json")):
        raise FileNotFoundError(f"{run}: no fold*/ models")
    if json.loads((run / "classes.json").read_text()) != list(classes):
        raise ValueError(f"{name}: class order differs from train")
    run_cfg = json.loads((run / "config.json").read_text())
    max_len = run_cfg.get("max_len", 512)
    pooling = run_cfg.get("pooling", "last")
    base = lora_base(run_cfg)
    if base:
        print(f"  {name}: LoRA folds on {base}")
    t0 = time.time()
    if self_check and base:
        probs[name], p = E.predict_with_fold_models(run, test.text, max_len, base_model=base,
                                                    check_texts=train.text.iloc[va], pooling=pooling)
        ref = None
        if (run / "metrics.json").exists():
            ref = json.loads((run / "metrics.json").read_text())["history"]["0"][-1]["val_bal_acc"]
        print(f"self-check {name} fold0: bal_acc {balanced_accuracy_score(y[va], p.argmax(1)):.4f} "
              f"(training {ref}), nan {bool(np.isnan(p).any())}, {len(va)} passages")
    else:
        probs[name] = E.predict_with_fold_models(run, test.text, max_len, base_model=base, pooling=pooling)
    print(f"{name} done ({time.time() - t0:.0f}s)")

# %%
blended = E.blend([probs[n] for n in cfg["runs"]], np.array(cfg["weights"]))
pred = blended.argmax(1)

# Prompt grouping: cluster test passages back into prompts, then use each model
# at most once per prompt (see grouping.py: +13 points on train OOF, but -1.8 on the LB).
if cfg.get("group_assign", False):  # hurt on the public LB (0.396 -> 0.378)
    t0 = time.time()
    groups = G.cluster_prompts(test.text)
    p = np.exp(blended - blended.max(1, keepdims=True))
    pred = G.assign_within_groups(p / p.sum(1, keepdims=True), groups)
    sizes = np.bincount(groups)
    print(f"grouping: {len(sizes)} groups, sizes {sizes.min()}-{sizes.max()} "
          f"(median {int(np.median(sizes))}), {(pred != blended.argmax(1)).mean():.1%} of "
          f"predictions changed ({time.time() - t0:.0f}s)")

sub = pd.DataFrame({"id": test.id, "model": classes[pred]})
E.validate_submission(sub, test, classes)
sub.to_parquet(OUT / "submission.parquet", index=False)
print(f"wrote {OUT / 'submission.parquet'} ({len(sub)} rows)")
print(sub.model.value_counts().to_string())
