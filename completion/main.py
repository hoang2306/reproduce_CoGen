import argparse
import yaml
import logging
import torch
import time
import os
import sys
import random
import numpy as np
from torch.utils.data import DataLoader
from dataset_comp import BundleTrainDataset, BundleDataset, get_features

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config.yaml")
DEFAULT_DATA_PATH = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "data"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from dataset_source import add_dataset_arguments, resolve_dataset_args, needs_writable_output, writable_rq_dir
from experiment_tracking import ExperimentTracker, add_tracking_arguments
from train_vq import Trainer
from modules.dmbr import DMBR

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def parse_args():
    parser = argparse.ArgumentParser(description="Train bundle completion with optional RQ stage")
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG,
                        help='path to yaml config file (grouped by dataset)')
    parser.add_argument("--device", type=str, default="cuda:0", help="gpu or cpu")
    add_dataset_arguments(parser, DEFAULT_DATA_PATH)
    add_tracking_arguments(parser)
    parser.add_argument('--seed', type=int, default=40, help='random seed')
    parser.add_argument('--vq_warmup_epochs', type=int, default=20, help='RQ epochs optimizing only VQ loss')
    parser.add_argument('--resume', type=bool, default=True, help='resume from checkpoint')
    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[4096, 4096, 4096, 4096],
                        help='codebook sizes for the feature channels; shared RQ requires all sizes to be equal')
    parser.add_argument('--rq_depth', type=int, default=3, help='number of residual quantization layers')
    parser.add_argument('--rq_chunk_size', '--rq-chunk-size', type=int, default=1024,
                        help='maximum vectors per distance block for K-means and VQ lookup; lower to reduce VRAM')
    parser.add_argument('--e_dim', type=int, default=64, help='embedding dimension')
    parser.add_argument('--recon_weight', type=float, default=1.0, help='weight for reconstruction loss')
    parser.add_argument('--vq_weight', type=float, default=0.05, help='weight for vector quantization loss')
    parser.add_argument('--beta', type=float, default=0.25, help='beta for commitment loss')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers for data loading')
    parser.add_argument('--epochs', type=int, default=200, help='number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='weight decay')
    parser.add_argument('--val_epoch', type=int, default=2, help='number of epochs between validations')
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="directory for completion checkpoints and exported RQ artifacts",
    )
    parser.add_argument(
        "--base_checkpoint", "--base-checkpoint",
        type=str,
        default=None,
        help="base checkpoint file for --stage rq; relative paths use the current working directory. "
             "Defaults to <output_dir>/best_recall_model.pth",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="base",
        choices=["base", "rq", "all"],
        help="training stage: base trains completion without RQ; rq trains RQ from a base checkpoint; all runs both stages",
    )
    parser.add_argument(
        "--train_vq",
        default=False,
        action="store_true",
        help="deprecated alias for --stage rq",
    )
    parser.add_argument('--name', type=str, default="ifashion", help='directory to save checkpoints')
    parser.add_argument("--bundle_ratio", default=0.5, type=float,
                        help="the ratio of reserved items in a bundle, [0, 0.25, 0,5, 0.75, 1, 1.25, 1.5, 1.75, 2]")
    parser.add_argument("--bundle_augment", default="IR",
                        type=str, help="ID (Item Dropout), IR (Item Replacement)")
    parser.add_argument("--cl_temp", default=0.01, type=float,
                        help="tau for bundle-level contrastive learning")
    parser.add_argument("--cl_alpha", default=0.5, type=float,
                        help="alpha for bundle-level contrastive learning")
    parser.add_argument("--attention", default='', type=str,
                        help="wether to use layernorm or w_v")
    parser.add_argument("--residual", default=False, action='store_true', help="whether to use residual connection in the fusion module")
    parser.add_argument("--trans_layer", default=1, type=int,
                        help="the number of layers for layernorm")
    parser.add_argument("--num_token", default=200, type=int,
                        help="the number of tokens (items in the bundle)")


    args, _ = parser.parse_known_args()

    # 2) load yaml and merge selected profile into args
    if args.config is not None:
        with open(args.config, "r") as f:
            cfg_all = yaml.safe_load(f) or {}

        profile = args.name
        if profile in cfg_all:
            cfg = cfg_all[profile]
            parser.set_defaults(**cfg)
        else:
            print(f"[WARNING] Profile '{profile}' not found in config file. Using default arguments.")
    # 3) final parse: CLI overrides yaml
    args = parser.parse_args()
    if args.rq_chunk_size < 1:
        parser.error("--rq_chunk_size must be at least 1")
    if args.base_checkpoint is not None and args.stage != "rq" and not args.train_vq:
        parser.error("--base_checkpoint requires --stage rq (or --train_vq)")
    resolve_dataset_args(args, parser, "completion")

    if args.output_dir is None:
        item_ids_file = getattr(args, "item_ids_file", None)
        if needs_writable_output(args):
            args.output_dir = writable_rq_dir(args)
        elif item_ids_file:
            output_subdir = os.path.dirname(item_ids_file)
            if output_subdir:
                args.output_dir = os.path.join(args.dataset_dir, output_subdir)
            else:
                args.output_dir = args.dataset_dir
        else:
            args.output_dir = args.name

    return args

def main():
    args = parse_args()
    if args.train_vq:
        print("[WARNING] --train_vq is deprecated; use --stage rq instead.")
        args.stage = "rq"

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    with ExperimentTracker(args, "completion", args.output_dir) as tracker:
        tracker.config({"runtime/device": str(device), "runtime/torch": torch.__version__,
                        "runtime/cuda": torch.version.cuda})
        features = get_features(args.data_path, args.name, device, dataset_dir=args.dataset_dir)
        bundle_dataset = BundleDataset(args, args.name, device=device)
        tracker.config({"dataset": {"users": bundle_dataset.num_users, "bundles": bundle_dataset.num_bundles,
                                    "items": bundle_dataset.num_items,
                                    "train_samples": len(bundle_dataset.bundle_train_data),
                                    "val_samples": len(bundle_dataset.bundle_val_data),
                                    "test_samples": len(bundle_dataset.bundle_test_data),
                                    "loader_workers": bundle_dataset.train_loader.num_workers},
                        "features/shapes": [list(feature.shape) if feature is not None else None for feature in features]})
        model = DMBR(args, device, features=features)
        trainer = Trainer(args, model, device, tracker=tracker)

        trainer.train(bundle_dataset, run_stage1=args.stage in ("base", "all"),
                      run_stage2=args.stage in ("rq", "all"))


if __name__ == '__main__':
    main()
 
