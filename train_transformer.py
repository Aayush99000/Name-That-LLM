"""Fine-tune a transformer classifier for Name That LLM with prompt-grouped CV.

Same folds as baseline.py (GroupKFold on prompt_id), so out-of-fold
probabilities can be ensembled with the TF-IDF models.

Examples:
    python train_transformer.py --model microsoft/deberta-v3-base
    python train_transformer.py --model microsoft/deberta-v3-large --lr 1e-5 --bs 8 --grad_accum 2
    python train_transformer.py --model Qwen/Qwen3-4B-Base --lora --lr 1e-4 --head_lr 1e-4 --epochs 2 --bs 8
    python train_transformer.py --model Qwen/Qwen3-4B-Base --lora ... --pooling mean --crop_min 0.6
    python train_transformer.py --smoke                                         # tiny CPU/GPU check
    python train_transformer.py --model unsloth/Meta-Llama-3.1-8B --lora ... --only_fold 0 \
        --extra_train ntl_open_pool.parquet --extra_per_class 2000 --epochs 1 --time_budget_min 50

--extra_train adds external passages (a parquet with text and model columns) to every
fold's training set; validation stays on the competition's own held-out prompts.
--time_budget_min makes a long --only_fold run fit short GPU slots: before the budget
runs out it saves a checkpoint and exits with code 75; rerunning the same command
resumes from it (same data order, optimizer and schedule).

Outputs (in --out_root/<run_name>/): oof.npy, test_probs.npy, metrics.json,
classes.json, config.json, and fold*/ model weights if --save_models.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_cosine_schedule_with_warmup)

KAGGLE_DIR = Path("/kaggle/input/competitions/name-that-llm")
REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = (Path(os.environ["NTL_DATA_DIR"]) if os.environ.get("NTL_DATA_DIR")
            else KAGGLE_DIR if KAGGLE_DIR.exists() else REPO_DIR / "data")
DEFAULT_OUT = Path(f"/scratch/{os.environ.get('USER', 'user')}/name-that-llm/runs")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=None, help="LR for the classifier head (default 10x lr)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only_fold", type=int, default=-1, help="run a single fold (for quick experiments)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", action="store_true", help="LoRA adapters (for decoder LLMs)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=None, help="default 2 * lora_r")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--pooling", choices=["last", "mean"], default="last",
                    help="decoder classifiers: last token (HF default) or mean over tokens (LLM2vec-style)")
    ap.add_argument("--crop_min", type=float, default=1.0,
                    help="train on random contiguous word spans keeping >= this fraction of words (1 = off)")
    ap.add_argument("--crop_prob", type=float, default=0.5, help="share of training passages cropped per epoch")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="autocast dtype; auto = bf16 if supported else fp16")
    ap.add_argument("--save_models", action="store_true")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--out_root", default=str(DEFAULT_OUT))
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 fold, 1 epoch, short seqs")
    ap.add_argument("--extra_train", help="parquet of external passages (text, model) added to every fold's training set")
    ap.add_argument("--extra_per_class", type=int, default=-1, help="cap of external passages per model (-1 = all)")
    ap.add_argument("--time_budget_min", type=float, default=0,
                    help="with --only_fold: checkpoint and exit (code 75) after this many minutes; rerun to resume")
    return ap.parse_args()


CHECKPOINT_EXIT = 75


def load_extra(args, classes):
    """External training passages, capped per class with a fixed seed (same rows on every resume)."""
    cols = ["text", "model"]
    pool = pd.read_parquet(args.extra_train)
    if "flag_near_train_prompt" in pool:  # open-pool rows written from prompts like train's: keep CV honest
        pool = pool[~pool.flag_near_train_prompt.astype(bool)]
    pool = pool[cols]
    unknown = set(pool.model) - set(classes)
    if unknown:
        raise ValueError(f"extra_train labels not in train: {sorted(unknown)}")
    if args.extra_per_class >= 0:
        pool = pool.sample(frac=1, random_state=args.seed).groupby("model").head(args.extra_per_class)
    pool = pool.reset_index(drop=True)
    pool["label"] = pool.model.map({c: i for i, c in enumerate(classes)})
    print(f"extra_train: {len(pool)} passages, {pool.model.value_counts().min()}-"
          f"{pool.model.value_counts().max()} per model", flush=True)
    return pool


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDS(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


class CropDS(Dataset):
    """Training passages, each cropped with probability `crop_prob` to a random
    contiguous span keeping U(crop_min, 1) of its words; re-tokenized per item.
    More (if overlapping) samples per model from the same 150 passages."""

    def __init__(self, texts, labels, tok, max_len, crop_min, crop_prob):
        self.words = [t.split(" ") for t in texts]
        self.labels, self.tok, self.max_len = labels, tok, max_len
        self.crop_min, self.crop_prob = crop_min, crop_prob

    def __len__(self):
        return len(self.words)

    def __getitem__(self, i):
        words = self.words[i]
        if random.random() < self.crop_prob:  # torch seeds `random` per DataLoader worker
            keep = max(1, round(len(words) * random.uniform(self.crop_min, 1.0)))
            start = random.randint(0, len(words) - keep)
            words = words[start:start + keep]
        item = dict(self.tok(" ".join(words), truncation=True, max_length=self.max_len))
        item["labels"] = int(self.labels[i])
        return item


def enable_mean_pooling(model):
    """Classify from the mean of all token states instead of the last token (LLM2vec-style).

    Decoder *ForSequenceClassification models apply their linear `score` head to
    every position, then keep the last non-pad one. A linear head commutes with
    averaging, so replacing each position's logits by their attention-masked mean
    makes that pick return score(mean hidden state). Done with hooks, so it works
    unchanged under peft (head wrapped by modules_to_save) and at inference.
    Returns the hook handles.
    """
    heads = [(n, m) for n, m in model.named_modules() if n.split(".")[-1] == "score"]
    if not heads:
        raise ValueError("mean pooling needs a decoder classifier with a `score` head")
    _, head = min(heads, key=lambda nm: len(nm[0]))  # outermost (peft wrapper if present)
    state = {}

    def grab_mask(module, args, kwargs):
        state["mask"] = kwargs.get("attention_mask")

    def mean_logits(module, inputs, out):
        if out.dim() != 3:  # only per-token logits (batch, seq, classes) get pooled
            return out
        mask = state.get("mask")
        m = (torch.ones(out.shape[:2], device=out.device) if mask is None
             else mask.to(out.device, torch.float32)).unsqueeze(-1)
        mean = (out.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return mean.unsqueeze(1).expand_as(out).to(out.dtype)

    return [model.register_forward_pre_hook(grab_mask, with_kwargs=True),
            head.register_forward_hook(mean_logits)]


def load_model(args, n_classes, tok, amp_dtype=None):
    # transformers v5 loads in the checkpoint's dtype by default; DeBERTa-v3
    # ships fp16 weights, and AdamW on fp16 params goes NaN after one step.
    # Keep fp32 master weights and let autocast handle bf16/fp16 compute.
    # With LoRA the frozen base can stay in half precision (a 4-8B decoder in
    # fp32 would not fit); only the adapters and head are trained, in fp32.
    base_dtype = (amp_dtype or torch.float32) if args.lora else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=n_classes, dtype=base_dtype)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha or 2 * args.lora_r,
                         lora_dropout=args.lora_dropout, target_modules="all-linear")
        model = get_peft_model(model, cfg)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
    if args.pooling == "mean":
        enable_mean_pooling(model)
    return model


def param_groups(model, args):
    head_lr = args.head_lr or args.lr * 10
    head_keys = ("classifier", "score", "pooler")
    groups = {"body_decay": [], "body_nodecay": [], "head": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in head_keys):
            groups["head"].append(p)
        elif p.ndim < 2 or "norm" in n.lower() or n.endswith(".bias"):
            groups["body_nodecay"].append(p)
        else:
            groups["body_decay"].append(p)
    return [
        {"params": groups["body_decay"], "lr": args.lr, "weight_decay": args.wd},
        {"params": groups["body_nodecay"], "lr": args.lr, "weight_decay": 0.0},
        {"params": groups["head"], "lr": head_lr, "weight_decay": 0.0},
    ]


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def save_checkpoint(path, model, opt, sched, scaler, epoch, next_batch, running, history):
    state = {"trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
             "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
             "epoch": epoch, "next_batch": next_batch, "running": running, "history": history,
             "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                     torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # never leave a half-written checkpoint


def load_checkpoint(path, model, opt, sched, scaler):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(ck["trainable"]) != trainable:
        raise ValueError(f"{path}: trainable parameters differ from this model")
    model.load_state_dict(ck["trainable"], strict=False)
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    py, npy, cpu, cuda = ck["rng"]
    random.setstate(py)
    np.random.set_state(npy)
    torch.set_rng_state(cpu)
    if cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda)
    return ck["epoch"], ck["next_batch"], ck["running"], ck["history"]


def train_fold(args, fold, tr_df, va_df, te_df, tok, collate, n_classes, device, amp_dtype, out_dir):
    t_job = time.time()
    seed_everything(args.seed + fold)
    model = load_model(args, n_classes, tok, amp_dtype).to(device)

    if args.crop_min < 1:
        tr_ds = CropDS(tr_df.text, tr_df.label.to_numpy(), tok, args.max_len, args.crop_min, args.crop_prob)
    else:
        tr_ds = TextDS(tr_df.text, tr_df.label.to_numpy(), tok, args.max_len)
    va_ds = TextDS(va_df.text, va_df.label.to_numpy(), tok, args.max_len)
    te_ds = TextDS(te_df.text, None, tok, args.max_len)
    dl_kw = dict(collate_fn=collate, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    n_batches = len(tr_ds) // args.bs  # drop_last

    def epoch_batches(epoch):
        # Fixed order per (seed, fold, epoch), so a resumed run sees the batches it had not reached.
        perm = np.random.default_rng([args.seed, fold, epoch]).permutation(len(tr_ds))
        return [perm[i * args.bs:(i + 1) * args.bs].tolist() for i in range(n_batches)]

    va_dl = DataLoader(va_ds, batch_size=args.bs * 2, **dl_kw)
    te_dl = DataLoader(te_ds, batch_size=args.bs * 2, **dl_kw)

    opt = torch.optim.AdamW(param_groups(model, args), lr=args.lr)
    steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    ckpt = out_dir / f"ckpt_fold{fold}.pt"
    start_epoch, start_batch, running, history = 0, 0, 0.0, []
    if ckpt.exists():
        start_epoch, start_batch, running, history = load_checkpoint(ckpt, model, opt, sched, scaler)
        print(f"fold {fold}: resumed at epoch {start_epoch + 1} batch {start_batch}/{n_batches}", flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        first = start_batch if epoch == start_epoch else 0
        if epoch != start_epoch:
            running = 0.0
        tr_dl = DataLoader(tr_ds, batch_sampler=epoch_batches(epoch)[first:], **dl_kw)
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(tr_dl, start=first):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels) / args.grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at fold {fold} epoch {epoch + 1} step {step} "
                    f"(precision {args.precision}, amp {amp_dtype}); try --precision fp32")
            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            running += loss.item() * args.grad_accum
            if ((step + 1) % args.grad_accum == 0 and step + 1 < n_batches and args.time_budget_min
                    and time.time() - t_job > args.time_budget_min * 60):
                save_checkpoint(ckpt, model, opt, sched, scaler, epoch, step + 1, running, history)
                print(f"fold {fold}: checkpointed at epoch {epoch + 1} batch {step + 1}/{n_batches} "
                      f"({(time.time() - t_job) / 60:.0f} min); rerun to resume", flush=True)
                sys.exit(CHECKPOINT_EXIT)
        va_probs = predict(model, va_dl, device, amp_dtype)
        bal = balanced_accuracy_score(va_df.label, va_probs.argmax(1))
        nll = float(-np.log(va_probs[np.arange(len(va_df)), va_df.label] + 1e-12).mean())
        history.append({"epoch": epoch + 1, "train_loss": running / n_batches, "val_bal_acc": bal,
                        "val_nll": nll, "secs": time.time() - t0})
        print(f"fold {fold} epoch {epoch + 1}: loss {history[-1]['train_loss']:.4f} "
              f"val_bal_acc {bal:.4f} val_nll {nll:.4f} ({history[-1]['secs']:.0f}s)", flush=True)

    # Fixed epoch count (no best-epoch picking) keeps the OOF score honest.
    te_probs = predict(model, te_dl, device, amp_dtype)
    if args.save_models:
        # fp16 halves the upload size for Kaggle; inference runs under autocast anyway.
        # A LoRA model saves only its adapters and head; the base comes from args.model.
        model.to(torch.float16).save_pretrained(out_dir / f"fold{fold}")
        tok.save_pretrained(out_dir / f"fold{fold}")
    ckpt.unlink(missing_ok=True)
    del model, opt
    torch.cuda.empty_cache()
    return va_probs, te_probs, history


def main():
    args = parse_args()
    if args.smoke:
        args.epochs, args.max_len, args.only_fold = 1, 128, 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" or args.precision == "fp32":
        amp_dtype = None
    elif args.precision == "auto":
        # is_bf16_supported() is True on V100 via slow emulation; require native bf16 (sm80+).
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    print(f"device {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), amp {amp_dtype}")

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    classes = sorted(train.model.unique())
    train["label"] = train.model.map({c: i for i, c in enumerate(classes)})

    if args.time_budget_min and args.only_fold < 0:
        raise SystemExit("--time_budget_min needs --only_fold (one fold per job)")
    extra = load_extra(args, classes) if args.extra_train else None

    run_name = args.run_name or (args.model.split("/")[-1] + ("-smoke" if args.smoke else ""))
    out_dir = Path(args.out_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out_dir / "classes.json").write_text(json.dumps(classes))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    collate = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

    oof = np.zeros((len(train), len(classes)))
    filled = np.zeros(len(train), dtype=bool)
    te_probs, histories = [], {}
    folds = list(GroupKFold(n_splits=args.folds).split(train, train.label, train.prompt_id))
    for fold, (tr_idx, va_idx) in enumerate(folds):
        if args.only_fold >= 0 and fold != args.only_fold:
            continue
        tr_df, va_df = train.iloc[tr_idx], train.iloc[va_idx]
        if args.smoke:
            tr_df, va_df = tr_df.sample(64, random_state=0), va_df.sample(36, random_state=0)
            va_idx = va_df.index.to_numpy()
        if extra is not None:
            tr_df = pd.concat([tr_df[["text", "label"]], extra[["text", "label"]]], ignore_index=True)
        va_p, te_p, hist = train_fold(args, fold, tr_df, va_df, test, tok, collate,
                                      len(classes), device, amp_dtype, out_dir)
        oof[va_idx] = va_p
        filled[va_idx] = True
        te_probs.append(te_p)
        histories[fold] = hist
        np.save(out_dir / "oof.npy", oof)  # checkpoint after every fold
        np.save(out_dir / "oof_filled.npy", filled)

    done = filled
    y = train.label.to_numpy()[done]
    pred = oof[done].argmax(1)
    metrics = {
        "run": run_name, "n_oof": int(done.sum()),
        "bal_acc": balanced_accuracy_score(y, pred),
        "nll": float(-np.log(oof[done][np.arange(done.sum()), y] + 1e-12).mean()),
        "per_class_recall": {c: float((pred[y == i] == i).mean()) for i, c in enumerate(classes) if (y == i).any()},
        "history": histories,
    }
    np.save(out_dir / "test_probs.npy", np.mean(te_probs, axis=0))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n{run_name}: OOF balanced accuracy {metrics['bal_acc']:.4f}  nll {metrics['nll']:.4f}  "
          f"(n={metrics['n_oof']})  -> {out_dir}")


if __name__ == "__main__":
    main()
