"""Recover prompt groups in unlabeled text and assign each model once per group.

Every prompt in train was answered by all 18 models exactly once, and passages
for the same prompt share its topic and usually its opening words. So test
passages can be clustered back into prompt groups (size-capped average-linkage
on word TF-IDF), and within each group the classifier's probabilities turned
into a one-to-one model assignment (Hungarian matching). That fixes errors
where two passages in a group both look like the same model.

On train OOF (submitted TF-IDF + DeBERTa-large blend), with 0/15/30% of passages
dropped at random to mimic unequal per-model test counts:
    clustering ARI          0.994 / 0.991 / 0.990
    argmax                  0.402 / 0.404 / 0.397
    oracle prompt groups    0.536 / 0.494 / 0.460
    clustered groups        0.534 / 0.490 / 0.457

    python grouping.py      # re-run that evaluation

On the hidden test set it did NOT transfer: public LB 0.396 without grouping vs
0.378 with it (2026-11-29). Test prompts are evidently not "each model once", so
the notebook leaves grouping off unless blend.json sets "group_assign": true.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

EPS = 1e-12


def content_vectors(texts):
    """Topic features: lowercase word 1-2 grams without stop words (style is noise here)."""
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                          sublinear_tf=True, min_df=2 if len(texts) >= 50 else 1)
    return vec.fit_transform(texts)


def capped_agglomerative(sim, cap=18, min_sim=0.04):
    """Average-linkage agglomeration that never builds a group larger than `cap`
    and stops when the closest allowed pair is less similar than `min_sim`.
    Unlike a fixed cluster count, this copes with prompts that lost passages."""
    n = len(sim)
    S = sim.astype(np.float64)
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n)
    labels = np.arange(n)
    while True:
        allowed = np.where(size[:, None] + size[None, :] <= cap, S, -np.inf)
        a, b = np.unravel_index(np.argmax(allowed), allowed.shape)
        if allowed[a, b] < min_sim:
            break
        # Lance-Williams update for average linkage: merge b into a.
        S[a] = (size[a] * S[a] + size[b] * S[b]) / (size[a] + size[b])
        S[:, a] = S[a]
        S[a, a] = -np.inf
        S[b], S[:, b] = -np.inf, -np.inf
        size[a] += size[b]
        size[b] = 0
        labels[labels == b] = a
    return np.unique(labels, return_inverse=True)[1]


def cluster_prompts(texts, group_size=18, min_sim=0.04):
    """Prompt-group label per passage (min_sim tuned on train: 0.03-0.05 all give ARI >= 0.986)."""
    texts = list(texts)
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = content_vectors(texts)
    return capped_agglomerative((X @ X.T).toarray(), group_size, min_sim)


def assign_within_groups(probs, groups, extra_penalty=2.0):
    """One-to-one model assignment inside each group.

    Groups larger than the number of classes get extra copies of every class,
    each further copy costing `extra_penalty` nats, so duplicates go to the
    passages that most strongly want them.
    """
    n_classes = probs.shape[1]
    logp = np.log(probs + EPS)
    pred = probs.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        copies = int(np.ceil(len(idx) / n_classes))
        cost = np.concatenate([-logp[idx] + k * extra_penalty for k in range(copies)], axis=1)
        rows, cols = linear_sum_assignment(cost)
        pred[idx[rows]] = cols % n_classes
    return pred


def main():
    import json
    from pathlib import Path

    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score

    import baseline as B
    from ensemble import blend

    train = pd.read_csv(B.DATA_DIR / "train.csv")
    classes = np.array(sorted(train.model.unique()))
    y = train.model.map({c: i for i, c in enumerate(classes)}).to_numpy()
    pid = train.prompt_id.to_numpy()

    comps = {"tfidf": np.load("outputs/oof_tfidf_charword_lr.npy")}
    for run in ("deberta-v3-large", "deberta-v3-base"):
        d = Path("outputs") / run
        assert json.loads((d / "classes.json").read_text()) == list(classes)
        comps[run] = np.load(d / "oof.npy")
    blends = {
        "tfidf": comps["tfidf"],
        "tfidf+large (0.6/0.4, submitted)": blend([comps["tfidf"], comps["deberta-v3-large"]], [0.6, 0.4]),
        "tfidf+large+base (0.55/0.25/0.2)": blend(list(comps.values()), [0.55, 0.25, 0.20]),
    }
    for k, p in blends.items():
        if k != "tfidf":  # blend() returns log-space scores
            p = np.exp(p - p.max(1, keepdims=True))
            blends[k] = p / p.sum(1, keepdims=True)

    rng = np.random.default_rng(0)
    rows = []
    for frac in (1.0, 0.85, 0.7):  # test per-model counts are unequal: drop passages at random
        keep = np.arange(len(train)) if frac == 1.0 else np.sort(
            rng.choice(len(train), int(frac * len(train)), replace=False))
        groups = cluster_prompts(train.text.iloc[keep])
        oracle = pd.factorize(pid[keep])[0]
        for name, p in blends.items():
            p = p[keep]
            rows.append({"kept": frac, "ari": adjusted_rand_score(pid[keep], groups), "probs": name,
                         "argmax": balanced_accuracy_score(y[keep], p.argmax(1)),
                         "oracle": balanced_accuracy_score(y[keep], assign_within_groups(p, oracle)),
                         "clustered": balanced_accuracy_score(y[keep], assign_within_groups(p, groups))})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
