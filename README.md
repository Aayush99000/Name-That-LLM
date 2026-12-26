# Name That LLM

Tell which of 18 LLMs wrote a 40–250-word passage. Models are scored on balanced accuracy.

The solution blends three kinds of model:

- a TF-IDF + logistic regression baseline;
- fine-tuned DeBERTa-v3 classifiers;
- decoder LLMs (Qwen3, Mistral, Llama 3.1) fine-tuned with LoRA as classifiers.

The biggest gain came from extra training data: the public [Name That LLM open pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (CC BY / BY-SA / CC0) has 348k passages from the same 18 models, about 130 times the competition's train set.

The models are combined by a weighted average of log-probabilities. Every model uses the same 5-fold CV, grouped by `prompt_id`, because test prompts never appear in train.

## Results

| Blend (weights in brackets) | OOF bal. acc. | Nested CV | Public LB |
|---|---|---|---|
| TF-IDF + DeBERTa-v3-large | 0.402 | | 0.396 |
| TF-IDF + DeBERTa-v3-large + Qwen3-4B | 0.440 | | 0.433 |
| TF-IDF + DeBERTa + Qwen3-4B + Qwen3-8B [0.4, 0.15, 0.15, 0.3] | 0.466 | 0.456 | 0.467 |
| … + Mistral-7B [0.45, 0.15, 0.1, 0.15, 0.15] | 0.483 | 0.473 | 0.479 |
| TF-IDF + DeBERTa + Qwen3-8B + Mistral-7B + Llama-3.1-8B [0.45, 0.15, 0.15, 0.1, 0.15] | 0.499 | 0.483 | 0.476 |
| TF-IDF trained on train + open pool, alone (CPU-only notebook) | 0.503 | | 0.461 |
| Pool TF-IDF + Qwen3-8B + Mistral-7B + pool-trained Llama-3.1-8B [0.25, 0.15, 0.1, 0.5] | 0.621 | 0.619 | 0.576 |
| **… with Llama trained on 5,000 pool passages per model [0.25, 0.15, 0.05, 0.55]** | 0.636 | 0.636 | **0.598** |

OOF scores the blend with weights tuned on all of train, so it is optimistic. Nested CV tunes the weights on four prompt-grouped folds and scores the fifth. Differences under about 0.01 on the public LB are within noise: the Llama blend gained 0.01 in nested CV but not on the LB, while the 5k-pool Llama gained 0.017 in nested CV and 0.022 on the LB. Models trained with the pool score about 0.04 lower on the LB than in CV, while train-only blends scored about the same on both: the pool seems to resemble the competition's train set more than its hidden test set.

Single models (OOF; LoRA models use r=16, lr 1e-4, batch 8, 3 epochs unless noted):

| Model | OOF bal. acc. | OOF log-loss |
|---|---|---|
| TF-IDF (char + word, logistic regression) | 0.355 | 2.06 |
| DeBERTa-v3-large | 0.329 | 1.81 |
| Qwen3-4B LoRA | 0.403 | 1.77 |
| Qwen3-8B LoRA | 0.422 | 1.77 |
| Mistral-7B-v0.3 LoRA | 0.425 | 2.23 |
| Mistral-7B-v0.3 LoRA, 2 epochs | 0.430 | 1.56 |
| Llama-3.1-8B LoRA | 0.446 | 1.75 |
| TF-IDF, train + whole open pool | 0.503 | 1.54 |
| Qwen3-8B LoRA, train + pool (2,000 per model, 1 epoch) | 0.557 | 1.19 |
| Llama-3.1-8B LoRA, train + pool (2,000 per model, 1 epoch) | 0.558 | 1.18 |
| Mistral-7B-v0.3 LoRA, train + pool (2,000 per model, 1 epoch) | 0.565 | 1.18 |
| Llama-3.1-8B LoRA, train + pool (5,000 per model, 1 epoch) | **0.592** | 1.06 |

Different model families make different mistakes: Mistral agrees with Qwen3-8B on only 47% of passages, which is why it helps the blend more than a second Qwen. The 2-epoch Mistral is better calibrated but blends no better than the 3-epoch one.

The pool lifts every model by 0.10–0.15, and more pool data still helps the LLMs: 5,000 passages per model instead of 2,000 raise Llama from 0.558 to 0.592. Trained on the same extra data, the three pool LLMs mostly agree with each other: blending all three scores 0.577 in nested CV, and adding the pool Mistral and Qwen to the best blend gains under 0.01. The train-only Qwen and Mistral add more, because their mistakes differ. For TF-IDF the gain levels off: 3,000 pool passages per model give 0.461 OOF, 10,000 give 0.504, and the whole pool 0.503. Qwen3-4B trained with 2,000 per model on Kaggle's T4s (`kaggle/train_pool.py`, about 5.5 hours per fold) reached 0.518 on four folds and lowered the blend slightly.

Ideas that did not help:

- **Prompt grouping** (`grouping.py`) clusters test passages back into prompts and uses each model label at most once per prompt. It raised OOF a lot but lowered the public LB (0.378), so it is off by default.
- **Mean pooling and random crops** for Qwen3-4B (`--pooling mean`, `--crop_min`) lowered single-model OOF (0.369–0.383). Mean pooling added about 0.01 in nested CV as an extra blend member but nothing once Mistral was in.
- **Probability features** (`logprob_features.py`): per-token log-probability, entropy and rank statistics from frozen Qwen3-4B/8B base models, plus a Binoculars-style cross-model ratio. They score 0.185 alone and add nothing to the blend; they do not separate a model from its smaller variant.

## Files

| Path | Purpose |
|---|---|
| `baseline.py` | TF-IDF features, grouped CV, data paths |
| `train_transformer.py` | Fine-tunes a classifier with grouped CV, fully or with `--lora`, optionally with extra passages (`--extra_train`). Writes OOF and test probabilities and, with `--save_models`, fold weights |
| `fit_tfidf_pool.py` | Fits TF-IDF on train + the open pool and exports it as plain arrays (`tfidf.npz`), which the notebook applies with any scikit-learn version |
| `ensemble.py` | Searches blend weights on OOF predictions, predicts with saved fold models, writes `submission.parquet` |
| `merge_folds.py` | Merges single-fold runs (`--only_fold k`, one job per fold) into one run directory |
| `grouping.py` | Optional prompt clustering and per-prompt label assignment |
| `logprob_features.py` | Probability features from frozen base LMs (experiment; not in the blend) |
| `kaggle/submission.py` | Source of the offline Kaggle notebook. `build_notebook.py` turns it into the `.ipynb` |
| `kaggle/train_pool.py` | Kaggle script kernel that trains a LoRA model on train + the pool, one fold per T4, checkpointing before the 12-hour limit so a follow-up session can resume |
| `kaggle/stage_dataset.sh`, `kaggle/pack_dataset.py` | Assemble and pre-zip the Kaggle models dataset: code, fold weights, LoRA base weights and `blend.json` |
| `slurm/` | Batch jobs for training, notebook dry runs and Kaggle CLI uploads |
| `setup_env.sh`, `download_models.sh` | Cluster environment and HF model cache, both kept on `/scratch` |

## Usage

Put `train.csv` and `test.csv` in `data/`, or set `NTL_DATA_DIR`. The data is gitignored.

```bash
python baseline.py                                   # TF-IDF CV report
python train_transformer.py --model microsoft/deberta-v3-large --lr 1e-5 --bs 8 --grad_accum 2 --save_models
python train_transformer.py --model Qwen/Qwen3-8B-Base --lora --lr 1e-4 --head_lr 1e-4 --epochs 3 --bs 8 --save_models
python ensemble.py --runs outputs/deberta-v3-large outputs/qwen3-8B-lora --save_blend blend.json
```

On a Slurm cluster, wrap the training commands with `sbatch slurm/train_transformer.sbatch <args>`.

7–8B models fit short GPU slots (about 30 minutes per fold on an A6000) when each fold is its own job. Add `--grad_ckpt` on 48GB cards, then merge the folds:

```bash
for k in 0 1 2 3 4; do
  sbatch slurm/train_transformer.sbatch --model unsloth/Meta-Llama-3.1-8B --lora --lr 1e-4 --head_lr 1e-4 \
      --epochs 3 --bs 8 --grad_ckpt --only_fold $k --save_models --run_name llama31-8B-lora-f$k
done
python merge_folds.py --out runs/llama31-8B-lora runs/llama31-8B-lora-f{0,1,2,3,4}
```

### Training on the open pool

`--extra_train` adds external passages to every fold's training set; validation stays on the competition's held-out prompts. Pool passages flagged `flag_near_train_prompt` are dropped. At 2,000 passages per model a fold is about 38k passages, roughly 2.5 hours for one epoch on an A6000. `--time_budget_min` splits that across 1-hour GPU slots: the job saves a checkpoint and exits with code 75 before the budget runs out, and rerunning the same command resumes with the same data order, optimizer and schedule.

```bash
for k in 0 1 2 3 4; do   # rerun each fold's command until it stops exiting with 75
  python train_transformer.py --model unsloth/Meta-Llama-3.1-8B --lora --lr 1e-4 --head_lr 1e-4 \
      --epochs 1 --bs 8 --grad_ckpt --only_fold $k --save_models \
      --extra_train ntl_open_pool.parquet --extra_per_class 2000 --time_budget_min 48 \
      --run_name llama31-8B-pool2k-f$k
done
python merge_folds.py --out runs/llama31-8B-pool2k runs/llama31-8B-pool2k-f{0,1,2,3,4}
```

The TF-IDF fit on the whole pool (600k features) takes about 5 hours and 27 GB of RAM, too long for the notebook, so it is fitted offline:

```bash
python fit_tfidf_pool.py --pool ntl_open_pool.parquet --out runs/tfidf-openpool --oof outputs/oof_tfidf_openpool.npy
```

`unsloth/Meta-Llama-3.1-8B` is an ungated copy of `meta-llama/Llama-3.1-8B`; its safetensors have the same SHA-256 hashes. The Llama 3.1 Community License applies.

### Offline inference notebook

The notebook runs with internet off, so everything ships in a private dataset:

1. `bash kaggle/stage_dataset.sh blend.json RUN_DIR ...` stages the code, fold weights, LoRA base weights and exported TF-IDF models.
2. `python kaggle/pack_dataset.py` zips them.
3. Upload the dataset with `kaggle datasets version`, then push the notebook with `kaggle kernels push`. Use the T4 ×2 accelerator: 7–8B bases in fp16 do not fit one T4 and are split across both.

Wait until `kaggle datasets files` lists the new files before pushing the notebook. Kaggle reports the dataset as ready while it is still unpacking a large new version, and a notebook started then mounts the old one.

The notebook applies LoRA adapters without `peft`, because Kaggle's `peft` fails to import against its `torchao`. Each base model is loaded once and the adapters are swapped per fold. In the interactive run, the notebook re-scores fold 0 on its held-out passages as a self-check.

`slurm/test_submission.sbatch` runs the same notebook source against the staged dataset on cluster T4s before uploading.
