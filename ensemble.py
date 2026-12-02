"""Blend TF-IDF and transformer runs and write submission.parquet.

Components are combined by a weighted average of log-probabilities. Weights
are searched on out-of-fold (OOF) predictions, which all share the same
prompt-grouped folds (GroupKFold on prompt_id), or fixed with --weights.

Each transformer run dir (from train_transformer.py) needs oof.npy and
classes.json, plus one of:
  fold*/       saved fold models (train with --save_models): predicts test.csv here,
               which is what a Kaggle submission needs (hidden test set);
  test_probs.npy  test predictions made at training time (only valid for the
               same test.csv, e.g. the 3 example rows locally).

Usage:
    python ensemble.py --runs outputs/deberta-v3-base
    python ensemble.py --runs RUN_A RUN_B --weights 0.6 0.2 0.2   # tfidf first
    python ensemble.py --no_tfidf --runs RUN_A RUN_B
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import baseline as B

EPS = 1e-9


# ---------------------------------------------------------------- components

def tfidf_component(train, test, kind="char+word", model_name="logreg"):
    """OOF probs via the same grouped CV as everything else, test probs from a full-train fit."""
    res, oof, classes, _ = B.run_cv(train, kind, model_name)
    Xtr, Xte = B.build_features(kind, train.text, test.text)
    m = B.make_model(model_name).fit(Xtr, train.model)
    assert list(m.classes_) == list(classes)
    print(f"[tfidf {kind}/{model_name}] OOF balanced accuracy {res['bal_acc']:.4f}")
    return oof, m.predict_proba(Xte)


def load_tokenizer(path):
    """AutoTokenizer, falling back to the raw tokenizer.json for older transformers
    versions that can't read a tokenizer_config.json written by transformers v5."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as e:  # noqa: BLE001 - any load failure gets the fallback
        print(f"  AutoTokenizer failed ({type(e).__name__}: {e}); loading tokenizer.json directly")
        cfg = json.loads((Path(path) / "tokenizer_config.json").read_text())
        special = {k: cfg[k] for k in ("bos_token", "eos_token", "unk_token", "sep_token",
                                       "pad_token", "cls_token", "mask_token")
                   if isinstance(cfg.get(k), str)}
        tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(path) / "tokenizer.json"), **special)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class LoraSwap:
    """Per-fold LoRA adapters on one frozen base model, without peft.

    Kaggle's image pairs peft 0.21 with a torchao that peft rejects at load time,
    so adapters are applied by hand. They stay unmerged, as forward hooks adding
    (alpha / r) * B @ A @ x to each adapted Linear (as peft computes it), so the
    base weights are never modified and are loaded once for all folds; `load`
    swaps in a fold's adapters and its trained head (modules_to_save).
    """

    PREFIX = "base_model.model."

    def __init__(self, model):
        self.model = model
        self.modules = dict(model.named_modules())
        self.params = dict(model.named_parameters())
        self.handles = []

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    @staticmethod
    def _hook(a, b):
        def hook(module, inputs, output):
            x = inputs[0]
            return output + ((x.to(a.dtype) @ a.T) @ b.T).to(output.dtype)
        return hook

    def load(self, fold_dir):
        import torch
        from safetensors.torch import load_file

        self.clear()
        fold_dir = Path(fold_dir)
        cfg = json.loads((fold_dir / "adapter_config.json").read_text())
        unsupported = [k for k in ("use_dora", "use_rslora", "fan_in_fan_out", "alpha_pattern",
                                   "rank_pattern", "lora_bias") if cfg.get(k)]
        if unsupported:
            raise NotImplementedError(f"{fold_dir}: manual LoRA does not handle {unsupported}")
        scale = cfg["lora_alpha"] / cfg["r"]
        state = load_file(fold_dir / "adapter_model.safetensors")
        adapted = replaced = 0
        with torch.no_grad():
            for key, value in state.items():
                name = key[len(self.PREFIX):]
                if ".lora_B." in key:
                    continue
                if ".lora_A." in key:
                    module = self.modules[name.replace(".lora_A.weight", "")]
                    w = module.weight
                    a = value.to(w.device, w.dtype)
                    b = (scale * state[key.replace(".lora_A.", ".lora_B.")].float()).to(w.device, w.dtype)
                    self.handles.append(module.register_forward_hook(self._hook(a, b)))
                    adapted += 1
                else:  # head saved via modules_to_save, e.g. score.weight
                    target = self.params[name]
                    if target.shape != value.shape:
                        raise ValueError(f"{key}: shape {tuple(value.shape)} vs model {tuple(target.shape)}")
                    target.copy_(value.to(target.dtype))
                    replaced += 1
        if adapted == 0 or replaced == 0:
            raise ValueError(f"{fold_dir}: applied {adapted} LoRA pairs and {replaced} head tensors")
        return self.model


def _chunked(paths, work, label, chunk=64 << 20, workers=16, min_mb_s=10):
    """Run work(path, offset, chunk) over every `chunk`-sized piece of `paths` on
    `workers` threads. Returns False (after printing why) if the first ~1GB moves
    slower than `min_mb_s`, so a slow disk costs at most that first pass."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    paths = [Path(p) for p in paths]
    jobs = [(p, off) for p in paths for off in range(0, p.stat().st_size, chunk)]
    if not jobs:
        return True
    t0, done = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(work, p, off, chunk) for p, off in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            done += f.result()
            rate = done / 1e6 / max(time.time() - t0, 1e-9)
            if i == workers and i < len(futures) and rate < min_mb_s:
                for g in futures:
                    g.cancel()
                print(f"  {label} skipped: {rate:.1f} MB/s on the first {done / 1e9:.1f}GB")
                return False
    dt = time.time() - t0
    print(f"  {label} {done / 1e9:.1f}GB in {dt:.0f}s ({done / 1e6 / max(dt, 1e-9):.0f} MB/s)")
    return True


def _pread(path, offset, size):
    import os
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.pread(fd, size, offset)
    finally:
        os.close(fd)


def prefetch(paths):
    """Read weight files in large parallel chunks so the model load that follows
    hits the page cache.

    safetensors loads through mmap, i.e. many small reads. On Kaggle's network-backed
    /kaggle/input those ran at ~1 MB/s (Qwen3-8B took 3.9h to load), while large
    parallel reads ran at ~850 MB/s.
    """
    _chunked(paths, lambda p, off, n: len(_pread(p, off, n)), "prefetched")


def local_copy(src, tmp_root=None):
    """Copy a weights folder to local disk with large parallel reads and return the
    copy, or None when there is not enough free space or the source is slow.

    Prefetching alone was not enough for Qwen3-8B on Kaggle: 16.4GB of page cache
    plus the model being built did not fit in RAM, cached pages were dropped, and
    the load fell back to slow small reads (42 min). Local-disk reads stay fast.
    Set NTL_LOCAL_TMP to choose the directory (default: the system temp dir).
    """
    import os
    import shutil
    import tempfile

    src = Path(src)
    files = [f for f in src.iterdir() if f.is_file()]
    size = sum(f.stat().st_size for f in files)
    root = Path(tmp_root or os.environ.get("NTL_LOCAL_TMP") or tempfile.gettempdir())
    free = shutil.disk_usage(root).free
    if free < size + 2e9:
        print(f"  local copy skipped: {free / 1e9:.1f}GB free in {root}, need {size / 1e9:.1f}GB")
        return None
    dst = Path(tempfile.mkdtemp(prefix=f"{src.name}-", dir=root))
    for f in files:
        with open(dst / f.name, "wb") as out:
            out.truncate(f.stat().st_size)

    def copy(path, offset, n):
        data = _pread(path, offset, n)
        fd = os.open(dst / path.name, os.O_WRONLY)
        try:
            os.pwrite(fd, data, offset)
        finally:
            os.close(fd)
        return len(data)

    if not _chunked(files, copy, f"copied to {root}:"):
        shutil.rmtree(dst, ignore_errors=True)
        return None
    return dst


def load_base_model(base, n_classes, dtype, device):
    """The frozen base for LoRA folds, on one GPU, or split across all of them
    when it does not fit on one (Qwen3-8B in fp16 is ~16.4GB vs a T4's 15GB)."""
    import torch
    from transformers import AutoModelForSequenceClassification

    kw = dict(num_labels=n_classes, dtype=dtype)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        index = Path(base) / "model.safetensors.index.json"
        size = json.loads(index.read_text())["metadata"]["total_size"] if index.exists() else 0
        free = torch.cuda.mem_get_info(0)[0]
        if size > 0.75 * free:
            n = torch.cuda.device_count()
            print(f"  splitting {size / 1e9:.1f}GB base across {n} GPUs ({free / 1e9:.1f}GB free on GPU 0)")
            return AutoModelForSequenceClassification.from_pretrained(base, device_map="auto", **kw)
    return AutoModelForSequenceClassification.from_pretrained(base, **kw).to(device)


def predict_with_fold_models(run_dir, texts, max_len, base_model=None, check_texts=None, pooling="last"):
    """Average softmax over saved fold models; imports torch only when needed.

    Folds are full checkpoints, or LoRA adapters + head (train_transformer.py --lora)
    applied to one base model loaded once: `base_model` (a local dir, needed offline
    on Kaggle) or else the base path recorded at training time. With `check_texts`,
    also returns fold0's probabilities on them (a self-check on held-out passages).
    `pooling` must match training (config.json "pooling").
    """
    import gc
    import shutil
    import time

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding

    from train_transformer import TextDS, enable_mean_pooling, predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    dtype = torch.float32 if device.type == "cpu" else amp  # CPU needs fp32
    fold_dirs = sorted(Path(run_dir).glob("fold*"))
    lora = (fold_dirs[0] / "adapter_config.json").exists()
    tok = load_tokenizer(fold_dirs[0])

    def run(model, tok, texts):
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id
        dl = DataLoader(TextDS(texts, None, tok, max_len), batch_size=32,
                        collate_fn=DataCollatorWithPadding(tok, pad_to_multiple_of=8))
        return predict(model, dl, device, amp)

    swap = None
    if not lora:
        prefetch([f for d in fold_dirs for f in d.glob("*.safetensors")])
    if lora:
        base = base_model or json.loads((fold_dirs[0] / "adapter_config.json").read_text())["base_model_name_or_path"]
        copy = None
        if Path(str(base)).is_dir():
            copy = local_copy(base)
            if copy is None:
                prefetch(sorted(Path(base).glob("*.safetensors")))
        t0 = time.time()
        n_classes = len(json.loads((Path(run_dir) / "classes.json").read_text()))
        swap = LoraSwap(load_base_model(copy or base, n_classes, dtype, device))
        if pooling == "mean":
            enable_mean_pooling(swap.model)
        if copy is not None:
            shutil.rmtree(copy, ignore_errors=True)  # weights now live on the GPU(s)
        print(f"  loaded base {Path(str(base)).name} once ({time.time() - t0:.0f}s)")

    probs, check = [], None
    for fold_dir in fold_dirs:
        t0 = time.time()
        if lora:
            model = swap.load(fold_dir)
        else:
            tok = load_tokenizer(fold_dir)
            model = AutoModelForSequenceClassification.from_pretrained(fold_dir, dtype=dtype).to(device)
            if pooling == "mean":
                enable_mean_pooling(model)
        t1 = time.time()
        probs.append(run(model, tok, texts))
        if check_texts is not None and fold_dir.name == "fold0":
            check = run(model, tok, check_texts)
        print(f"  predicted with {fold_dir.name} (load {t1 - t0:.0f}s, predict {time.time() - t1:.0f}s)")
        if not lora:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if swap is not None:
        swap.clear()
        del swap, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mean = np.mean(probs, axis=0)
    return (mean, check) if check_texts is not None else mean


def run_component(run_dir, classes, test):
    run_dir = Path(run_dir)
    run_classes = json.loads((run_dir / "classes.json").read_text())
    if run_classes != list(classes):
        raise ValueError(f"{run_dir}: class order differs from train")
    filled_path = run_dir / "oof_filled.npy"
    if filled_path.exists() and not np.load(filled_path).all():
        raise ValueError(f"{run_dir}: OOF incomplete (single-fold or smoke run?)")
    oof = np.load(run_dir / "oof.npy")

    if any(run_dir.glob("fold*")):
        run_cfg = json.loads((run_dir / "config.json").read_text())
        print(f"[{run_dir.name}] predicting test with saved fold models")
        te = predict_with_fold_models(run_dir, test.text, run_cfg.get("max_len", 512),
                                      pooling=run_cfg.get("pooling", "last"))
    elif (run_dir / "test_probs.npy").exists():
        te = np.load(run_dir / "test_probs.npy")
        if len(te) != len(test):
            raise ValueError(f"{run_dir}: test_probs.npy has {len(te)} rows but test.csv has {len(test)}; "
                             "retrain with --save_models to predict a new test set")
    else:
        raise FileNotFoundError(f"{run_dir}: no fold*/ models and no test_probs.npy")
    return oof, te


# ---------------------------------------------------------------- blending

def blend(probs_list, weights):
    return sum(w * np.log(p + EPS) for w, p in zip(weights, probs_list))


def simplex_grid(k, step):
    n = round(1 / step)
    for combo in itertools.product(range(n + 1), repeat=k - 1):
        if sum(combo) <= n:
            yield np.array([*combo, n - sum(combo)]) / n


def search_weights(oofs, y, step):
    if len(oofs) == 1:
        return np.array([1.0]), balanced_accuracy_score(y, oofs[0].argmax(1))
    best_w, best_s = None, -1.0
    for w in simplex_grid(len(oofs), step):
        s = balanced_accuracy_score(y, blend(oofs, w).argmax(1))
        if s > best_s + 1e-9:
            best_w, best_s = w, s
    return best_w, best_s


def validate_submission(sub, test, classes):
    assert list(sub.columns) == ["id", "model"]
    assert sub.id.is_unique and len(sub) == len(test) and set(sub.id) == set(test.id)
    assert sub.model.notna().all() and set(sub.model) <= set(classes)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="transformer run directories")
    ap.add_argument("--no_tfidf", action="store_true")
    ap.add_argument("--weights", nargs="*", type=float, help="fixed weights (tfidf first, then runs)")
    ap.add_argument("--step", type=float, default=0.05, help="weight grid step")
    ap.add_argument("--out", default="submission.parquet")
    ap.add_argument("--save_blend", help="write the chosen components and weights to this JSON "
                                         "(read by the Kaggle notebook as blend.json)")
    args = ap.parse_args()

    train = pd.read_csv(B.DATA_DIR / "train.csv")
    test = pd.read_csv(B.DATA_DIR / "test.csv")
    classes = np.array(sorted(train.model.unique()))
    y = train.model.map({c: i for i, c in enumerate(classes)}).to_numpy()

    names, oofs, tests = [], [], []
    if not args.no_tfidf:
        o, t = tfidf_component(train, test)
        names.append("tfidf"); oofs.append(o); tests.append(t)
    for r in args.runs:
        o, t = run_component(r, classes, test)
        print(f"[{Path(r).name}] OOF balanced accuracy {balanced_accuracy_score(y, o.argmax(1)):.4f}")
        names.append(Path(r).name); oofs.append(o); tests.append(t)
    if not names:
        ap.error("nothing to blend")

    if args.weights:
        if len(args.weights) != len(names):
            ap.error(f"--weights needs {len(names)} values for {names}")
        w = np.array(args.weights) / sum(args.weights)
        score = balanced_accuracy_score(y, blend(oofs, w).argmax(1))
    else:
        w, score = search_weights(oofs, y, args.step)
    print("\nweights: " + ", ".join(f"{n}={x:.2f}" for n, x in zip(names, w)))
    print(f"blended OOF balanced accuracy {score:.4f}"
          + ("" if args.weights else "  (weights tuned on OOF: slightly optimistic)"))
    if args.save_blend:
        Path(args.save_blend).write_text(json.dumps(
            {"runs": names, "weights": [round(float(x), 4) for x in w], "oof_bal_acc": round(score, 4)},
            indent=2))
        print(f"wrote {args.save_blend}")

    pred = classes[blend(tests, w).argmax(1)]
    sub = pd.DataFrame({"id": test.id, "model": pred})
    validate_submission(sub, test, classes)
    sub.to_parquet(args.out, index=False)
    print(f"\nwrote {args.out} ({len(sub)} rows)")
    print(sub.model.value_counts().to_string())


if __name__ == "__main__":
    main()
