import os
import sys
import argparse
import yaml
import logging
import random
import numpy as np
import torch
import datetime
import time
import math
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

# 添加项目根目录到路径
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config.yaml")
DEFAULT_DATA_PATH = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "data"))
from dataset_source import add_dataset_arguments, resolve_dataset_args, artifact_path
from experiment_tracking import ExperimentTracker, add_tracking_arguments

# 自定义模块导入 (假设这些文件在当前或父目录下可用)
from dataset_gene import BundleBertDataset
from model import PBS_Gen, SetHungarianMatcher, SetCriterion, inference_item_id
from metric import print_all_metrics_new, compute_metrics_from_res

# ==========================================
# 1. 工具函数: 日志 & 随机种子
# ==========================================

def setup_logger(save_dir, log_file_name="train_en.log"):
    """配置日志系统，同时输出到控制台和文件"""
    logger = logging.getLogger("BundleRec")
    logger.setLevel(logging.INFO)
    
    # 防止重复添加 handler
    if logger.handlers:
        return logger

    # 格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # 文件 Handler
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    fh = logging.FileHandler(os.path.join(save_dir, log_file_name), mode='w', encoding='utf-8')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # 控制台 Handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except AttributeError:
        pass

def get_grouped_params(model, learning_rate, weight_decay):
    no_decay = ['bias', 'LayerNorm.weight', 'norm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() 
                       if not any(nd in n for nd in no_decay) and p.requires_grad],
            'weight_decay': weight_decay,
            'lr': learning_rate
        },
        {
            'params': [p for n, p in model.named_parameters() 
                       if any(nd in n for nd in no_decay) and p.requires_grad],
            'weight_decay': 0.0,
            'lr': learning_rate
        }
    ]
    return optimizer_grouped_parameters


def evaluate(model, test_dataloader, id_corpus, device, logger, dataset_config, tracker=None, epoch=0,
             split="test"):
    if split not in ("val", "test"):
        raise ValueError(f"Unknown evaluation split: {split}")
    evaluation_started = time.perf_counter()
    model.eval()
    logger.info(f"Starting evaluation on {len(test_dataloader.dataset)} samples...")
    
    pad_token = dataset_config.item_pad_token
    bundle_pad_token = dataset_config.bundle_pad_token
    
    res = []
    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating", leave=False):
            B, N = batch["input_b_ids"].shape
            
            input_i_ids = batch['input_i_ids'].to(device)   # [B, N, 4]
            input_i_mask = input_i_ids == pad_token
            input_i_ids[input_i_mask] = 0 # 临时填充用于 embedding lookup
            
            input_i_ids_seq = id_corpus[input_i_ids].view(B, N, 4, 16)
            input_i_ids_seq = input_i_ids_seq.masked_fill(input_i_mask.unsqueeze(-1), -1)
            
            input_b_ids = batch['input_b_ids'].to(device)
            bundle_mask = (input_b_ids == bundle_pad_token)  # [B, N]

            logits, generated_features = model(
                user_id=batch["user_id"].to(device),
                history_bundles=input_i_ids_seq, 
                history_item_mask=input_i_mask, 
                bundle_mask=bundle_mask
            ) 
            
            predicted_items = inference_item_id(model, logits, beam_size=5)
            target_b_ids_cpu = batch['target_b_ids'].cpu().numpy()
            target_i_ids_reshaped = batch['target_i_ids'].view(B, -1, 4).cpu().numpy()
            
            for b in range(B):
                valid_mask = (target_b_ids_cpu[b] != bundle_pad_token)
                valid_bundles = target_i_ids_reshaped[b][valid_mask]
                
                g_list = valid_bundles.tolist()
                pred_list = predicted_items[b]
                res.append((g_list, pred_list))

    avg_recall, avg_precision = compute_metrics_from_res(res)
    
    logger.info(f"====== {split.capitalize()} Results ======")
    logger.info(f"Recall:    {avg_recall:.4f}")
    logger.info(f"Precision: {avg_precision:.4f}")
    
    evaluation_metrics = {f"{split}/item_recall": avg_recall, f"{split}/item_precision": avg_precision,
                          f"{split}/samples": len(res)}
    for topk in (1, 5):
        if any(groundtruth for groundtruth, _ in res):
            _, _, prec, recall, ndcg, mrr, jacc, count, _, _ = print_all_metrics_new(dataset_config.data_name, res, topk)
            evaluation_metrics.update({f"{split}/{metric}@{topk}": float(value / count)
                                       for metric, value in (("precision", prec), ("recall", recall),
                                                             ("ndcg", ndcg), ("mrr", mrr),
                                                             ("mean_jaccard", jacc), ("diversity_score", -jacc))})
    evaluation_metrics["time/evaluation_seconds"] = time.perf_counter() - evaluation_started
    if tracker is not None:
        phase = "final_test" if split == "test" else ("initial_validation" if epoch == 0 else "validation")
        tracker.log(evaluation_metrics, epoch=epoch, phase=phase)
        if split == "test":
            tracker.summary({f"final/{key}": value for key, value in evaluation_metrics.items() if key.startswith("test/")})
    model.train() # 切回训练模式
    return avg_recall


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG,
                        help='path to yaml config file (grouped by dataset)')
    parser.add_argument("--name", type=str, default="ifashion", help="dataset name (used to select config profile)")
    parser.add_argument("--device", type=str, default="cuda:1", help="Device to use (e.g., cuda:0)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Directory to save models")
    parser.add_argument("--note", type=str, default="", help="Custom note to write into the log file (e.g. experiment description)")
    add_dataset_arguments(parser, DEFAULT_DATA_PATH)
    add_tracking_arguments(parser)
    parser.add_argument('--epochs', type=int, default=50, help='training epochs')
    parser.add_argument('--val_epoch', type=int, default=2, help='epochs between evaluations')
    parser.add_argument('--num_workers', type=int, default=10, help='data loader workers')
    parser.add_argument('--validation_file', '--validation-file', default=None,
                        help='separate user-bundle validation file; default: user_bundle_valid.txt or user_bundle_val.txt')
    parser.add_argument('--rq_dir', '--rq-dir', default=None,
                        help='folder containing exported codebooks.pt, bundle_pool.pt and item_ids.pt')
    parser.add_argument('--lr', type=float, default=5e-4, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='weight decay')
    parser.add_argument('--batch_size', type=int, default=128, help='training batch size')
    parser.add_argument("--e_dim", type=int, default=64, help="embedding dimension")
    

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
    resolve_dataset_args(args, parser, "generation")

    return args


def main():
    args = parse_args()

    device_str = args.device if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    args.stage = "generation"
    with ExperimentTracker(args, "generation", args.checkpoint_dir) as tracker:
        tracker.set_stage("generation")
        tracker.config({"runtime/device": str(device), "runtime/torch": torch.__version__,
                        "runtime/cuda": torch.version.cuda,
                        "generation/feature_mse_optimization_weight": 0.0,
                        "generation/inference_beam_size": 5})
        run_training(args, device, tracker)


def run_training(args, device, tracker):
    if args.epochs < 1 or args.val_epoch < 1:
        raise ValueError("epochs and val_epoch must be at least 1")
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
        
    logger = setup_logger(args.checkpoint_dir)
    logger.info(f"Using device: {device}")
    
    logger.info("="*30)
    logger.info(f"Experiment Start Time: {datetime.datetime.now()}")
    if args.note:
        logger.info(f"Make a Note: {args.note}")  
    logger.info("="*30)

    set_seed(args.seed)

    logger.info("Loading datasets...")
    train_data = BundleBertDataset(data_name=args.name, phase="train", data_dir=args.dataset_dir)
    val_data = BundleBertDataset(data_name=args.name, phase="valid", data_dir=args.dataset_dir,
                                validation_file=args.validation_file)
    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("Generation requires non-empty train and validation splits")
    tracker.config({"dataset": {"users": train_data.user_num, "bundles": train_data.bundle_num,
                                "items": train_data.item_num, "train_samples": len(train_data),
                                "val_samples": len(val_data), "validation_file": val_data.validation_file,
                                "history_max_length": train_data.max_len,
                                "target_max_length": train_data.max_len_target,
                                "loader_workers": args.num_workers}})
    
    train_dataloader = DataLoader(
        train_data, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers
    )
    
    val_dataloader = DataLoader(
        val_data,
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )

    id_corpus_path = artifact_path(args, args.item_ids_file)
    if not os.path.exists(id_corpus_path):
        raise FileNotFoundError(f"ID Corpus not found at {id_corpus_path}. Train completion RQ first or pass --rq_dir.")

    id_corpus = torch.load(id_corpus_path).to(device)
    logger.info("Initializing model...")
    model = PBS_Gen(args, train_data.item_num, device).to(device)
    tracker.model_info(model)
    tracker.config({"rq_files": {"item_ids": id_corpus_path,
                                 "codebooks": artifact_path(args, args.codebook_file),
                                 "bundle_pool": artifact_path(args, args.aggerator_file)},
                    "rq/item_ids_shape": list(id_corpus.shape)})

    matcher = SetHungarianMatcher()
    criterion = SetCriterion(matcher)

    optimizer = AdamW(
        params=filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    tracker.optimizer_info(optimizer)

    logger.info("Start Training...")
    best_val_recall = None
    best_epoch = None
    best_path = os.path.join(args.checkpoint_dir, "model_best.pt")
    val_interval = args.val_epoch
    total_epochs = args.epochs
    evaluate(model, val_dataloader, id_corpus, device, logger, val_data, tracker, epoch=0, split="val")

    for epoch in range(total_epochs):
        epoch_started = time.perf_counter()
        tracker.phase = "train"
        model.train()
        total_loss = 0.0
        component_sums = {"cross_entropy": 0.0, "feature_mse": 0.0}
        
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=True)
        
        for step, batch in enumerate(pbar):
            batch_started = time.perf_counter()
            B, N = batch["input_b_ids"].shape
            
            input_i_ids = batch['input_i_ids'].to(device)   # [B, N, 4]
            input_i_mask = input_i_ids == train_data.item_pad_token
            input_i_ids[input_i_mask] = 0

            input_i_ids_seq = id_corpus[input_i_ids].view(B, N, 4, 16)
            input_i_ids_seq = input_i_ids_seq.masked_fill(input_i_mask.unsqueeze(-1), -1)

            target_i_ids = batch['target_i_ids'].to(device)[:, 0, :] # 取第一个作为 target?
            target_ids_seq = id_corpus[target_i_ids].view(B, 4, 16)

            input_b_ids = batch['input_b_ids'].to(device)
            bundle_mask = (input_b_ids == train_data.bundle_pad_token)

            optimizer.zero_grad()
            target_emb = model.get_item_embedding_with_mask(target_ids_seq.view(B*4, -1)).view(B, 4, 4, -1)
            
            logits, pred_channel_feats = model(
                user_id=batch["user_id"].to(device),
                history_bundles=input_i_ids_seq, 
                history_item_mask=input_i_mask, 
                bundle_mask=bundle_mask
            )
            
            loss, components = criterion(logits, pred_channel_feats, target_i_ids, target_emb, return_components=True)
            
            loss.backward()
            diagnostics = tracker.batch_diagnostics(optimizer, device)
            optimizer.step()
            
            current_loss = loss.item()
            total_loss += current_loss
            for key, value in components.items():
                component_sums[key] += value.item()
            tracker.log_batch({"total_loss": current_loss,
                               **{key: value.item() for key, value in components.items()}},
                              diagnostics, epoch + 1, step + 1, B, time.perf_counter() - batch_started)
            
            if step % 10 == 0:
                pbar.set_postfix({"loss": f"{current_loss:.4f}"})
        
        avg_loss = total_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch+1} finished. Avg Loss: {avg_loss:.4f}")
        tracker.log({"train/epoch/total_loss": avg_loss,
                     **{f"train/epoch/{key}": value / len(train_dataloader) for key, value in component_sums.items()}},
                    epoch=epoch + 1)

        if (epoch + 1) % val_interval == 0 or epoch + 1 == total_epochs:
            logger.info(f"Running evaluation at epoch {epoch+1}...")
            curr_recall = evaluate(model, val_dataloader, id_corpus, device, logger, val_data, tracker,
                                   epoch=epoch + 1, split="val")
            if not math.isfinite(curr_recall):
                raise ValueError("Validation item recall must be finite")
            
            if best_val_recall is None or curr_recall > best_val_recall:
                best_val_recall = curr_recall
                best_epoch = epoch + 1
                torch.save({"model_state_dict": model.state_dict(), "epoch": best_epoch,
                            "best_val_item_recall": best_val_recall,
                            "selection_split": "val", "selection_metric": "val/item_recall"}, best_path)
                tracker.record_files("best-model", [best_path], metadata={"epoch": epoch + 1,
                                     "selection_split": "val", "best_val_item_recall": best_val_recall})
                tracker.summary({"best/epoch": epoch + 1})
                logger.info(f"New best validation model found! (Recall: {best_val_recall:.4f})")
            tracker.summary({"best/val/item_recall": best_val_recall,
                             "checkpoint/selection_metric": "val/item_recall"})
        tracker.log({"time/epoch_seconds": time.perf_counter() - epoch_started}, epoch=epoch + 1, phase="train")

    # The test split is loaded/evaluated only after the validation decision is final.
    checkpoint = torch.load(best_path, map_location=device)
    if checkpoint.get("selection_split") != "val":
        raise ValueError("Final evaluation requires a validation-selected generation checkpoint")
    model.load_state_dict(checkpoint["model_state_dict"])
    tracker.summary({"checkpoint/loaded_path": os.path.abspath(best_path), "checkpoint/loaded_epoch": best_epoch})
    test_data = BundleBertDataset(data_name=args.name, phase="test", data_dir=args.dataset_dir)
    test_dataloader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    tracker.config({"dataset/test_samples": len(test_data)})
    evaluate(model, test_dataloader, id_corpus, device, logger, test_data, tracker, epoch=best_epoch, split="test")
    tracker.summary({"status": "finished", "epochs_completed": total_epochs})

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception("An error occurred during execution.")
        raise
