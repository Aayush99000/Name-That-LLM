"""Train a LoRA classifier on train + the open pool on Kaggle's T4 x2, one fold per GPU.

Runs as a Kaggle script kernel with internet on (the base model comes from the HF Hub).
Inputs to attach: the `name-that-llm` competition, `aayushkatoch/name-that-llm-models`
(only its `code/` folder is used) and `crtproduction/name-that-llm-open-pool`.

Each GPU trains one fold at a time with train_transformer.py --only_fold. Every fold
gets a time budget that ends before Kaggle's 12-hour limit; an unfinished fold saves a
checkpoint (exit 75). A later version that attaches this kernel's output as an input
copies the runs back and resumes those folds; a full 2k-per-model Qwen3-4B run takes two
sessions (kernels name-that-llm-train-pool-s1 and -s2, each attaching the previous output).

MODE "bench" trains folds 0 and 1 for BENCH_MIN minutes to measure speed; "full" runs
every fold in FOLDS. Outputs go to /kaggle/working/runs/<RUN>-f<k>/.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
MODE = "full"
BENCH_MIN = 12
MODEL = "Qwen/Qwen3-4B-Base"
RUN = "qwen3-4B-pool2k"
PER_CLASS = 2000
FOLDS = [0, 1, 2, 3, 4]
SESSION_MIN = 11 * 60 + 15  # stay under Kaggle's 12-hour limit
MARGIN_MIN = 10             # after the budget: validation predictions and saving
MIN_START_MIN = 40          # don't start a fold with less time than this left
TRAIN_ARGS = ["--lora", "--lr", "1e-4", "--head_lr", "1e-4", "--epochs", "1", "--bs", "8", "--grad_ckpt",
              "--save_models", "--extra_per_class", str(PER_CLASS)]

WORK = Path("/kaggle/working")
OUT = WORK / "runs"
HF_HOME = "/tmp/hf"  # outside /kaggle/working, so the base model is not saved as output


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def find(pattern, ok=lambda p: True):
    hits = [Path(p) for p in sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)]
    hits = [p for p in hits if ok(p)]
    if not hits:
        raise FileNotFoundError(f"no input matches {pattern}")
    return hits[0]


code = find("code/train_transformer.py").parent
data = find("train.csv", lambda p: (p.parent / "test.csv").exists() and (p.parent / "sample_submission.parquet").exists()).parent
pool = find("ntl_open_pool.parquet")
log(f"code {code} | data {data} | pool {pool}")
# The train_transformer.py in the models dataset reads /kaggle/input/competitions/name-that-llm
# or else <its folder>/data, and Kaggle does not always mount the competition there. Run a copy
# whose data/ points at wherever the competition is mounted.
CODE = Path("/tmp/ntl_code")
shutil.copytree(code, CODE, dirs_exist_ok=True)
(CODE / "data").unlink(missing_ok=True)
(CODE / "data").symlink_to(data)
code = CODE

# Kaggle ships a torchao older than peft accepts; peft raises when it adds LoRA layers
# (not at import). peft does not need torchao for LoRA, so remove it.
TORCHAO_CHECK = "import peft; from peft.import_utils import is_torchao_available; is_torchao_available()"
if subprocess.run([sys.executable, "-c", TORCHAO_CHECK], capture_output=True).returncode:
    log("peft rejects the installed torchao; uninstalling torchao")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run([sys.executable, "-c", TORCHAO_CHECK + "; print('peft', peft.__version__)"], check=True)

os.environ["HF_HOME"] = HF_HOME
from huggingface_hub import snapshot_download  # noqa: E402

t = time.time()
snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
log(f"downloaded {MODEL} ({time.time() - t:.0f}s)")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)

# Resume: runs saved by an earlier version of this kernel, attached as an input.
OUT.mkdir(parents=True, exist_ok=True)
for prev in sorted(glob.glob(f"/kaggle/input/**/runs/{RUN}-f*", recursive=True)):
    dst = OUT / Path(prev).name
    if not dst.exists():
        shutil.copytree(prev, dst)
        log(f"copied earlier run {prev}")


def done(fold):
    return (OUT / f"{RUN}-f{fold}" / "metrics.json").exists()


def launch(fold, gpu, budget_min):
    cmd = [sys.executable, str(code / "train_transformer.py"), "--model", MODEL, *TRAIN_ARGS,
           "--extra_train", str(pool), "--only_fold", str(fold), "--time_budget_min", f"{budget_min:.1f}",
           "--run_name", f"{RUN}-f{fold}", "--out_root", str(OUT)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), NTL_DATA_DIR=str(data), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    fh = open(WORK / f"log_f{fold}.txt", "a")
    log(f"fold {fold} on GPU {gpu}, budget {budget_min:.0f} min")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=WORK)


def tail(fold):
    lines = (WORK / f"log_f{fold}.txt").read_text(errors="replace").splitlines()
    return "\n".join(l for l in lines if "it/s" not in l)[-3000:]


def has_ckpt(fold):
    return (OUT / f"{RUN}-f{fold}" / f"ckpt_fold{fold}.pt").exists()


# Fresh folds first: a session that has leftover checkpointed folds starts its long fresh fold
# at once on one GPU while the other finishes the leftovers.
todo = [f for f in (FOLDS[:2] if MODE == "bench" else FOLDS) if not done(f)]
todo.sort(key=has_ckpt)
log(f"mode {MODE}, folds to train: {todo}")
running = {}
while todo or running:
    left = SESSION_MIN - (time.time() - T0) / 60
    for gpu in (0, 1):
        if gpu not in running and todo and left > MIN_START_MIN:
            fold = todo.pop(0)
            budget = BENCH_MIN if MODE == "bench" else left - MARGIN_MIN
            running[gpu] = (fold, launch(fold, gpu, budget))
            time.sleep(120)  # stagger model loading: both copies at once strain CPU RAM
    for gpu, (fold, proc) in list(running.items()):
        rc = proc.poll()
        if rc is None:
            continue
        del running[gpu]
        status = {0: "finished", 75: "checkpointed (resume in the next version)"}.get(rc, f"FAILED (exit {rc})")
        log(f"fold {fold}: {status}")
        if rc not in (0, 75):
            print(tail(fold), flush=True)
    if not running and todo and left <= MIN_START_MIN:
        log(f"not enough time left to start folds {todo}")
        break
    time.sleep(30)

# Speed summary from each fold's log, e.g. "checkpointed at epoch 1 batch 900/4769 (12 min)".
for fold in (FOLDS[:2] if MODE == "bench" else FOLDS):
    f = WORK / f"log_f{fold}.txt"
    if not f.exists():
        continue
    text = f.read_text(errors="replace")
    for line in text.splitlines():
        if re.search(r"extra_train:|trainable params|device |checkpointed|resumed|OOF balanced|Error", line):
            print(f"fold {fold} | {line.strip()[:200]}")
    m = re.findall(r"batch (\d+)/(\d+) \((\d+) min\)", text)
    if m and "resumed" not in text:  # minutes count from this session's start
        b, n, mins = map(int, m[-1])
        print(f"fold {fold}: {b}/{n} batches in {mins} min -> about {n / max(b, 1) * mins / 60:.1f} h per fold")
log("done; outputs: " + ", ".join(sorted(p.name for p in OUT.iterdir())))
