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
