import os
import sys
import argparse
import yaml
import logging
import random
import numpy as np
import torch
import datetime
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


def evaluate(model, test_dataloader, id_corpus, device, logger, dataset_config):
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
    
    logger.info("====== Test Results ======")
    logger.info(f"Recall:    {avg_recall:.4f}")
    logger.info(f"Precision: {avg_precision:.4f}")
    
    _, _, prec, recall, ndcg, mrr, _, _, _, _ =print_all_metrics_new("ifashion", res, 1) 
    _, _, prec, recall, ndcg, mrr, _, _, _, _ =print_all_metrics_new("ifashion", res, 5) 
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
    test_data = BundleBertDataset(data_name=args.name, phase="test", data_dir=args.dataset_dir)
    
    train_dataloader = DataLoader(
        train_data, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=10
    )
    
    test_dataloader = DataLoader(
        test_data, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=10
    )

    id_corpus_path = artifact_path(args, args.item_ids_file)
    if not os.path.exists(id_corpus_path):
        logger.error(f"ID Corpus not found at {id_corpus_path}")
        return

    id_corpus = torch.load(id_corpus_path).to(device)
    logger.info("Initializing model...")
    model = PBS_Gen(args, train_data.item_num, device).to(device)

    matcher = SetHungarianMatcher()
    criterion = SetCriterion(matcher)

    optimizer = AdamW(
        params=filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    logger.info("Start Training...")
    best_recall = 0.0
    val_interval = 2
    total_epochs = 50
    evaluate(model, test_dataloader, id_corpus, device, logger, test_data)

    for epoch in range(total_epochs):
        model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=True)
        
        for step, batch in enumerate(pbar):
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
            
            loss = criterion(logits, pred_channel_feats, target_i_ids, target_emb)
            
            loss.backward()
            optimizer.step()
            
            current_loss = loss.item()
            total_loss += current_loss
            
            if step % 10 == 0:
                pbar.set_postfix({"loss": f"{current_loss:.4f}"})
        
        avg_loss = total_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch+1} finished. Avg Loss: {avg_loss:.4f}")

        if (epoch + 1) % val_interval == 0:
            logger.info(f"Running evaluation at epoch {epoch+1}...")
            curr_recall = evaluate(model, test_dataloader, id_corpus, device, logger, test_data)
            
            if curr_recall > best_recall:
                best_recall = curr_recall
                best_path = os.path.join(args.checkpoint_dir, "model_best.pt")
                torch.save(model.state_dict(), best_path)
                logger.info(f"New best model found! (Recall: {best_recall:.4f})")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception("An error occurred during execution.")
        raise
