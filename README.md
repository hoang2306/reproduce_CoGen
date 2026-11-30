# CoGen

CoGen contains two parts for bundle recommendation:

- `completion/`: trains the bundle completion model and exports RQ item codes.
- `generation/`: trains the bundle generation model using the exported item codes.

## Install

```bash
pip install torch numpy scipy scikit-learn einops pyyaml tqdm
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
  by completion (or already included in the dataset).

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

Train the base completion model:

```bash
python completion/main.py --name ifashion --stage base 
```

Train RQ and export codes:

```bash
python completion/main.py --name ifashion --stage rq 
```

Train generation:

```bash
python generation/main.py --name ifashion 
```

You can also run both completion stages together:

```bash
python completion/main.py --name ifashion --stage all 
```
