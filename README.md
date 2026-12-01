# CoGen

CoGen contains two parts for bundle recommendation:

- `completion/`: trains the bundle completion model and exports RQ item codes.
- `generation/`: trains the bundle generation model using the exported item codes.

## Install

```bash
pip install torch numpy scipy scikit-learn einops pyyaml tqdm wandb
```

Use the PyTorch version that matches your CUDA environment.

## Data

Put datasets under `../data/<dataset_name>/` relative to this directory.

Dataset-specific settings are in `config.yaml`.

### Train on Kaggle with a dataset link

Install the optional dependency once in a notebook cell:

```python
%pip install kagglehub
```

Run from the repository folder. Paste your Kaggle dataset URL directly into
`--dataset_url`; no copying data or arranging `../data/<name>/` is needed:

```bash
!python completion/main.py --name ifashion --stage all --dataset_url "https://www.kaggle.com/datasets/OWNER/DATASET"
```

`--stage all` trains the base model, then RQ and exports the item codes. You can
also run `--stage base` and `--stage rq` separately with the same link.
The parser accepts `OWNER/DATASET`, versioned URLs ending in `/versions/N`,
and URLs with query parameters. `--dataset-url` is an alias.

The link is resolved using [KaggleHub](https://github.com/Kaggle/kagglehub).
Enable network access when needed and ensure your account can access the dataset.
For offline notebooks with an already attached dataset, pass its folder instead:

```bash
!python completion/main.py --name ifashion --stage all --data_path "/kaggle/input/YOUR-DATASET"
```

Both options automatically search nested directories for the CoGen files.
`--name` still selects the profile from `config.yaml`; it does not have to match
the Kaggle dataset slug or the folder containing the files. If several matching
datasets are found, pass the exact folder using `--data_path`.
The existing `--data_path` flag also accepts a Kaggle dataset URL.

The dataset must contain **preprocessed CoGen data**, not arbitrary raw data:

- Completion: `count.json`, `content_feature.pt`, `description_feature.pt`,
  `item_cf_feature.pt`, `bi_train.txt`, `bi_valid_input.txt`, `bi_valid_gt.txt`,
  `bi_test_input.txt`, `bi_test_gt.txt`.
- Generation: `count.json`, `bi_full.txt`, `user_bundle_train.txt`,
  `user_bundle_test.txt`, `user_cf_feature.pt`, plus the RQ artifacts exported
  by completion (or already included in the dataset). A separate validation file
  `user_bundle_valid.txt` (or `user_bundle_val.txt`) is also required for training;
  use `--validation_file /path/to/validation.txt` if stored separately.

For dataset links or read-only inputs, completion saves checkpoints and RQ
artifacts under `/kaggle/working/<name>/pt/` by default for the `ifashion` and
`poly` profiles. Outside Kaggle, the equivalent is `./outputs/<name>/pt/`.
The artifact subfolder follows `item_ids_file` in the selected config.
Override it with `--output_dir` if needed.

Generation accepts the same dataset link and automatically looks for exported
RQ artifacts from the preceding run before falling back to artifacts in the dataset:

```bash
!python generation/main.py --name ifashion --device cuda:0 --dataset_url "https://www.kaggle.com/datasets/OWNER/DATASET"
```

If completion used a custom `--output_dir`, pass that folder to generation
with `--rq_dir "/kaggle/working/my-rq-output"`.

## Run

### Weights & Biases logging

Both entry points log to W&B **offline by default**, so you can train before
adding an API key. Install `wandb` in the notebook first:

```python
%pip install wandb kagglehub
```

```bash
!python completion/main.py --name ifashion --stage all --dataset_url "https://www.kaggle.com/datasets/OWNER/DATASET" --wandb_project CoGen --wandb_run_name ifashion-completion
!python generation/main.py --name ifashion --device cuda:0 --dataset_url "https://www.kaggle.com/datasets/OWNER/DATASET" --wandb_project CoGen --wandb_run_name ifashion-generation
```

Each invocation creates one run. `--stage all` keeps both completion stages in
that run with separate `base/...` and `rq/...` metric names. Generation uses
`generation/...`. Every record includes `stage`, numeric `stage_id`, `phase`,
`global_step`, stage-local step, and epoch where applicable. `global_step`
never resets when base switches to RQ. RQ phases distinguish `codebook_init`,
`warmup` (VQ-only objective), and `finetune` (full objective).

| Logged data | Details |
| --- | --- |
| Configuration | Merged YAML + CLI arguments, seed, dataset URL/folder, output paths, batch size, epoch limits, augmentation, RQ settings, loss hyperparameters, optimizer type and group settings |
| Runtime and data | Python/platform/PyTorch/CUDA versions, actual device, users/bundles/items, train/validation/test sizes where available, feature shapes, actual loader workers; generation history/target lengths and input RQ paths |
| Model | Total, trainable and frozen parameter counts for each stage; parameter and gradient histograms every 100 steps by default |
| Completion batch and epoch losses | `total_loss`, `optimization_loss`, `b_loss`, `cl_b_loss`, `vq_loss`; warmup optimizes `vq_loss` even when `total_loss` differs |
| Completion evaluation | Periodic validation and test Recall/NDCG at 5, 10, 20, 40, 80; an additional final test evaluation per stage after restoring the best validation checkpoint; RQ code collision rate at evaluation intervals |
| Generation batch and epoch losses | `total_loss`, `cross_entropy`, diagnostic `feature_mse` |
| Generation evaluation | Initial and periodic validation, then one final test evaluation after restoring the best validation checkpoint; item precision/recall and bundle Precision/Recall/NDCG/MRR, mean Jaccard and the existing diversity score at 1 and 5, averaged over valid users (fractions, not percentages) |
| Optimization and performance | Per-group learning rate, weight decay, epsilon, Adam betas; gradient/parameter L2 norms before the update; batch duration, batch sample count and samples/sec; epoch/evaluation duration and RQ initialization/collision-check duration |
| GPU and system | Allocated/reserved/peak allocated CUDA memory on logged batches; W&B's standard CPU/RAM/GPU monitoring when supported by the environment |
| Best results and files | Best metric values, best epoch, checkpoint selection metric, loaded checkpoint path/epoch; saved checkpoint and RQ file paths/sizes, exported tensor shapes |
| Lifecycle | Run status (`finished`, `failed`, `interrupted`), error type on failure and total runtime; the run is explicitly finalized on success or exceptions |

Generation currently optimizes **cross-entropy only**: the original standalone
`+ 5.0 * ...` line did not contribute feature MSE to the returned loss. This
logging change preserves that objective and records feature MSE as a diagnostic,
with `generation/feature_mse_optimization_weight=0.0` in config.
Checkpoint selection uses **validation only**: completion uses validation
Recall@10 with validation NDCG@10 as a tiebreaker; generation uses validation
item recall. W&B records these as `best/val/...` and `checkpoint/selection_metric`.
Completion logs both validation and test at each `--val_epoch` interval and at
the last epoch, using the current epoch's model. Test scores are for monitoring
only and never affect checkpoint saving. Use `--val_epoch 1` to log both every
epoch (default interval: 2 epochs). Both splits appear in console, `metric.txt`,
and W&B under `base/val/...`, `base/test/...`, `rq/val/...`, and `rq/test/...`.
After each completion stage, the best validation checkpoint is restored and
test is evaluated again, with phase `final_test` and summary keys `final/test/...`.
Generation still evaluates validation periodically, with test run only at the
end after restoring its selected checkpoint.

The first finite validation result is saved even if its score is zero, and the
last epoch always includes validation even outside the `--val_epoch` interval.
RQ codes are exported from the restored best validation checkpoint.
New checkpoints include `selection_split=val`; RQ refuses older completion
checkpoints without that marker, so retrain the base stage with this branch.
Generation's `model_best.pt` now stores a checkpoint dictionary; load its weights
using `model.load_state_dict(torch.load(path)["model_state_dict"])`.

Generation does not create an implicit validation split or fall back to test.
Validation files use the same `user_id bundle_id` format as train/test. Relative
`--validation_file` paths are resolved under the dataset folder; absolute paths
allow a separately attached Kaggle file. Train and validation user-bundle pairs
must be disjoint. Empty, malformed, overlapping validation data, and using the
test file as validation, raise errors before training. Validation/test histories
use only training interactions; only users with targets are evaluated.

Scalar losses/optimizer statistics are logged every step by default. Reduce
overhead using `--wandb_log_every 10`; turn off histograms with
`--wandb_watch none`, or change their frequency with `--wandb_watch_freq 500`.
Epoch and evaluation metrics are always logged regardless of batch sampling.
`--wandb_mode disabled` disables W&B and does not require its package.

Local W&B logs go under the completion output folder or generation checkpoint
folder. Use `--wandb_dir /kaggle/working` to choose a common parent folder.
Checkpoint/RQ **metadata** is always recorded; add `--wandb_log_artifacts` to
also upload the actual weight/code files (or include them in offline artifact
records). Use `--wandb_entity`, `--wandb_group`, and `--wandb_tags` to organize runs.

When ready, set your key in a notebook cell and add `--wandb_mode online` to
the training command. The key is read from the environment, not from config:

```python
import os
from getpass import getpass

os.environ["WANDB_API_KEY"] = getpass("W&B API key: ")
```

For Kaggle Secrets, create a secret named `WANDB_API_KEY`, enable it for the
notebook and use this cell instead:

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

API keys and secret-like YAML fields are excluded from logged config. Existing
offline runs can be uploaded later using the local `offline-run-*` folder:

```bash
wandb sync /kaggle/working/ifashion/pt/wandb/offline-run-...
```

See the [W&B SDK](https://github.com/wandb/wandb) for authentication and offline
tracking details. Network access is needed for online logging and syncing.

Train the base completion model:

```bash
python completion/main.py --name ifashion --stage base 
```

Train RQ and export codes:

```bash
python completion/main.py --name ifashion --stage rq 
```

To load a base checkpoint attached as a read-only Kaggle input while writing
RQ results to a separate writable folder:

```bash
!python completion/main.py --name ifashion --stage rq --data_path "/kaggle/input/YOUR-DATASET" --base_checkpoint "/kaggle/input/YOUR-BASE-MODEL/best_recall_model.pth" --output_dir "/kaggle/working/ifashion-rq"
```

`--base_checkpoint` (alias `--base-checkpoint`) accepts a base-stage checkpoint
file with `model_state_dict`, `epoch`, and `selection_split="val"`, as saved by
completion on this branch. Older test-selected or unmarked checkpoints must be
retrained with validation selection. Relative paths
are resolved from the current working directory; `~` is supported. If omitted,
RQ loads `<output_dir>/best_recall_model.pth` exactly as before. An explicit
missing path raises an error rather than falling back to another checkpoint.
The input checkpoint is only read; RQ checkpoints, exported codes and default
W&B logs use `--output_dir`. W&B records the loaded checkpoint path and epoch.
This option is for `--stage rq` (including the legacy `--train_vq` alias);
`--stage all` uses the base checkpoint produced by its own first stage.

For shared RQ, `--num_emb_list 4096 4096 4096 4096` describes the four feature
channels, all using a shared codebook of size 4096 at each residual layer.
`--rq_depth` independently controls the number of residual layers; it does not
have to equal the number of feature channels. Unequal channel codebook sizes
are rejected because this model shares one RQ stack across channels.

RQ distance searches (K-means initialization, training and item-code export)
use blocks of `--rq_chunk_size 1024` vectors by default. They do not build
the `[vectors, centroids, embedding_dim]` broadcast tensor. With 4096 centroids
and float32, each distance block is about 16 MiB instead of the approximately
11.72 GiB broadcast needed for 12,000 vectors and 64 dimensions. Other model
and training tensors still use additional memory.

For less free VRAM on Kaggle, add `--rq_chunk_size 256` to the same RQ command
(about 4 MiB per distance block). This keeps the codebook size, RQ depth and
training batch size unchanged. Checkpoint tensor shapes are unchanged, so
existing validation-selected base checkpoints can be reused. W&B records the
chunk size in config.

Train generation:

```bash
python generation/main.py --name ifashion 
```

You can also run both completion stages together:

```bash
python completion/main.py --name ifashion --stage all 
```
