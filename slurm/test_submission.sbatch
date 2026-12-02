#!/bin/bash
# Dry-run the Kaggle notebook source against the staged dataset on a GPU,
# check LoRA folds give the same fold-0 validation score as in training (Kaggle's
# T4s run them in fp16, training used bf16), and check the tokenizer fallback.
#   sbatch --gres=gpu:t4:1 slurm/test_submission.sbatch   # Kaggle's GPU type
#   NTL_DATA_DIR=/path/with/train+test sbatch slurm/test_submission.sbatch   # other test set
#SBATCH --job-name=ntl-subtest
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/subtest_%j.out

set -euo pipefail
module purge
module load python/3.13.5
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=/scratch/$USER/envs/name-that-llm/bin/python
DS=/scratch/$USER/name-that-llm/kaggle_dataset
WORK=/scratch/$USER/name-that-llm/subtest
mkdir -p "$WORK"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$WORK"   # run outside the repo so code is imported from the staged dataset
NTL_DATA_DIR=${NTL_DATA_DIR:-$HOME/Name-That-LLM/data} NTL_MODELS_DIR=$DS NTL_OUT=$WORK $PY "$HOME/Name-That-LLM/kaggle/submission.py"

$PY - "$DS" <<'EOF'
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "code"))
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import ensemble as E
ds = Path(sys.argv[1])
train = pd.read_csv(Path.home() / "Name-That-LLM/data/train.csv")
classes = sorted(train.model.unique())
y = train.model.map({c: i for i, c in enumerate(classes)}).to_numpy()
_, va = next(GroupKFold(n_splits=5).split(train, y, train.prompt_id))
for fold0 in sorted(ds.glob("*/fold0/adapter_config.json")):
    run = fold0.parent.parent
    cfg = json.loads((run / "config.json").read_text())
    base = ds / "base" / cfg["model"].split("/")[-1]
    with tempfile.TemporaryDirectory() as tmp:  # a run dir holding only fold0
        for f in ("classes.json", "config.json", "fold0"):
            os.symlink(run / f, Path(tmp) / f)
        p = E.predict_with_fold_models(tmp, train.text.iloc[va], cfg.get("max_len", 512), base_model=base,
                                       pooling=cfg.get("pooling", "last"))
    ref = np.load(f"/scratch/{os.environ['USER']}/name-that-llm/runs/{run.name}/oof.npy")[va]
    print(f"{run.name} fold0 val: bal_acc here {balanced_accuracy_score(y[va], p.argmax(1)):.4f} "
          f"vs training {balanced_accuracy_score(y[va], ref.argmax(1)):.4f}, "
          f"argmax agreement {(p.argmax(1) == ref.argmax(1)).mean():.3f}, "
          f"max |dp| {np.abs(p - ref).max():.3f}, nan {np.isnan(p).any()}")
EOF

$PY - "$DS" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "code"))
import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerFast
fold = next(Path(sys.argv[1]).glob("deberta*/fold0"))
texts = pd.read_csv(Path.home() / "Name-That-LLM/data/train.csv").text[:300].tolist()
auto = AutoTokenizer.from_pretrained(fold)
raw = PreTrainedTokenizerFast(tokenizer_file=str(fold / "tokenizer.json"), pad_token="[PAD]")
a = auto(texts, truncation=True, max_length=512)["input_ids"]
b = raw(texts, truncation=True, max_length=512)["input_ids"]
print("tokenizer fallback identical ids:", a == b, "| pad id", auto.pad_token_id, raw.pad_token_id)
EOF
