# Name That LLM

Tell which of 18 LLMs wrote a 40–250-word passage. Models are scored on balanced accuracy.

The solution blends three kinds of model:

- a TF-IDF + logistic regression baseline;
- fine-tuned DeBERTa-v3 classifiers;
- Qwen3 base models fine-tuned with LoRA.

The models are combined by a weighted average of log-probabilities. Every model uses the same 5-fold CV, grouped by `prompt_id`, because test prompts never appear in train.

## Results

| Blend | OOF bal. acc. | Hidden test |
|---|---|---|
| TF-IDF + DeBERTa-v3-large | 0.402 | 0.396 |
| TF-IDF + DeBERTa-v3-large + Qwen3-4B LoRA | 0.440 | **0.433** |
| TF-IDF + DeBERTa-v3-large + Qwen3-4B + Qwen3-8B LoRA | 0.466 | not yet submitted |

Single models (OOF):

| Model | OOF bal. acc. |
|---|---|
| TF-IDF | 0.355 |
| DeBERTa-v3-large | 0.329 |
| Qwen3-4B LoRA | 0.403 |
| Qwen3-8B LoRA | 0.422 |

Prompt grouping (`grouping.py`) clusters test passages back into prompts and uses each model label at most once per prompt. It raised OOF a lot but lowered the hidden-test score (0.378), so it is off by default.

## Files

| Path | Purpose |
|---|---|
| `baseline.py` | TF-IDF features, grouped CV, data paths |
| `train_transformer.py` | Fine-tunes a classifier with grouped CV, fully or with `--lora`. Writes OOF and test probabilities and, with `--save_models`, fold weights |
| `ensemble.py` | Searches blend weights on OOF predictions, predicts with saved fold models, writes `submission.parquet` |
| `grouping.py` | Optional prompt clustering and per-prompt label assignment |
| `kaggle/submission.py` | Source of the offline Kaggle notebook. `build_notebook.py` turns it into the `.ipynb` |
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

### Offline inference notebook

The notebook runs with internet off, so everything ships in a private dataset:

1. `bash kaggle/stage_dataset.sh blend.json RUN_DIR ...` stages the code, fold weights and LoRA base weights.
2. `python kaggle/pack_dataset.py` zips them.
3. Upload the dataset with `kaggle datasets version`, then push the notebook with `kaggle kernels push`. Use the T4 ×2 accelerator, which Qwen3-8B needs.

The notebook applies LoRA adapters without `peft`, because Kaggle's `peft` fails to import against its `torchao`. Each base model is loaded once and the adapters are swapped per fold. In the interactive run, the notebook re-scores fold 0 on its held-out passages as a self-check.

`slurm/test_submission.sbatch` runs the same notebook source against the staged dataset on cluster T4s before uploading.
