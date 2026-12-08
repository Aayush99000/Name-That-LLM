"""Per-passage probability features from frozen base language models.

Each passage is scored by one or more causal LMs (no fine-tuning). For every token
we take its log-probability, the entropy of the model's next-token distribution and
the token's rank, then summarise them per passage (means, spread, quantiles, a
histogram). With two models that share a tokenizer we add cross-model statistics:
the gap in log-probability between them and a Binoculars-style ratio (the
passage's log-perplexity under one model divided by its cross-entropy against the
other model's predictions).

These describe how predictable a passage is, which is a different signal from the
style the fine-tuned classifiers learn: smaller or lower-temperature models tend to
write lower-entropy, more predictable text.

    python logprob_features.py --csv data/train.csv --out features/lp_train.npz \
        --models Qwen/Qwen3-4B-Base Qwen/Qwen3-8B-Base
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LP_BINS = [-np.inf, -10, -6, -4, -2, -1, -0.5, -0.1, 0.01]
QS = [0.1, 0.25, 0.5, 0.75, 0.9]


def token_stats(logits, ids):
    """logits (T, V) predicting ids (T,): per-token log-prob, entropy, rank, log-softmax."""
    logp_all = torch.log_softmax(logits.float(), -1)
    lp = logp_all.gather(-1, ids[:, None])[:, 0]
    ent = -(logp_all.exp() * logp_all).sum(-1)
    rank = (logp_all > lp[:, None]).sum(-1) + 1
    return lp, ent, rank, logp_all


def summarise(prefix, lp, ent, rank):
    lp, ent, rank = (t.cpu().numpy().astype(np.float64) for t in (lp, ent, rank))
    f = {}
    for name, v in (("lp", lp), ("ent", ent), ("gap", lp + ent)):
        f[f"{prefix}{name}_mean"] = v.mean()
        f[f"{prefix}{name}_std"] = v.std()
        for q in QS:
            f[f"{prefix}{name}_q{int(q * 100)}"] = np.quantile(v, q)
    f[f"{prefix}lp_min"] = lp.min()
    f[f"{prefix}rank1"] = (rank == 1).mean()
    f[f"{prefix}rank5"] = (rank <= 5).mean()
    f[f"{prefix}logrank_mean"] = np.log(rank).mean()
    hist = np.histogram(lp, LP_BINS)[0] / len(lp)
    for i, h in enumerate(hist):
        f[f"{prefix}lphist{i}"] = h
    # Same stats over the first and second half: does predictability drift?
    half = len(lp) // 2
    f[f"{prefix}lp_mean_h1"] = lp[:half].mean() if half else lp.mean()
    f[f"{prefix}lp_mean_h2"] = lp[half:].mean()
    return f


@torch.no_grad()
def run(texts, model_ids, max_len, bs, device):
    tok = AutoTokenizer.from_pretrained(model_ids[0])
    vocab_ok = all(AutoTokenizer.from_pretrained(m).get_vocab() == tok.get_vocab() for m in model_ids[1:])
    if not vocab_ok:
        raise ValueError("models must share a tokenizer")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    models = [AutoModelForCausalLM.from_pretrained(m, dtype=dtype).to(device).eval() for m in model_ids]
    names = [m.split("/")[-1] for m in model_ids]
    rows, t0 = [], time.time()
    for s in range(0, len(texts), bs):
        enc = tok(list(texts[s:s + bs]), truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        logits = [m(**enc).logits for m in models]
        for b in range(enc.input_ids.shape[0]):
            n = int(enc.attention_mask[b].sum())
            ids = enc.input_ids[b, 1:n]
            f = {"n_tokens": n, "tokens_per_word": n / max(1, len(texts[s + b].split()))}
            per = []
            for name, lg in zip(names, logits):
                lp, ent, rank, logp_all = token_stats(lg[b, :n - 1], ids)
                f.update(summarise(f"{name}_", lp, ent, rank))
                per.append((lp, logp_all))
            for i in range(len(per)):
                for j in range(len(per)):
                    if i == j:
                        continue
                    (lp_i, la_i), (_, la_j) = per[i], per[j]
                    # Cross-entropy of model i's log-probs under model j's distribution.
                    xent = -(la_j.exp() * la_i).sum(-1).mean()
                    f[f"bino_{names[i]}_{names[j]}"] = float(-lp_i.mean() / xent)
                    if i < j:
                        f[f"lpgap_{names[j]}_{names[i]}"] = float((per[j][0] - lp_i).mean())
            rows.append(f)
        if s // bs % 20 == 0:
            print(f"  {s + len(enc.input_ids)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base"])
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    print(f"{len(df)} passages, models {args.models}")
    feats = run(df.text.tolist(), args.models, args.max_len, args.bs, torch.device("cuda"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=feats.to_numpy(np.float32), names=np.array(feats.columns), id=df.id.to_numpy())
    print(f"wrote {args.out}: {feats.shape[1]} features")


if __name__ == "__main__":
    main()
