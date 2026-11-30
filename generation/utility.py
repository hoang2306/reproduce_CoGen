import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import argparse
from typing import OrderedDict


import logging
# import matplotlib.pyplot as plt
import os

def setup_logger(log_file):
    logger = logging.getLogger("TrainLogger")
    logger.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    formatter = logging.Formatter('[%(asctime)s] %(message)s', "%Y-%m-%d %H:%M:%S")
    ch.setFormatter(formatter)
    fh.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(ch)
        logger.addHandler(fh)
    return logger

# --- 全局配置 ---
class D_VQGenConfig:
    def __init__(self):
        self.num_codebooks = 3         # RQ深度
        self.codebook_size = 512       # 码本大小
        self.embed_dim = 64            # 基础Embedding维度
        self.hidden_dim = 256          # 模型内部隐藏层维度
        self.num_channels = 4          # 解耦通道数 (Common, Img, Txt, ID)
        self.bundle_size = 4           # Bundle内物品数量
        self.max_seq_len = 50          # 用户历史最大长度
        self.nhead = 4                 # Transformer头数
        self.num_layers = 2            # Transformer层数
        self.dropout = 0.1

def parse_args():
    parser = argparse.ArgumentParser(description="Train RQ-VAE")
    parser.add_argument("--device", type=str, default="cuda:1", help="gpu or cpu")
    parser.add_argument('--data_path', type=str, default="../data", help='data path')
    parser.add_argument('--resume', type=bool, default=True, help='resume from checkpoint')
    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[512,512,512, 512], help='number of embeddings for each embedding space')
    parser.add_argument('--e_dim', type=int, default=64, help='embedding dimension')
    parser.add_argument('--d_img', type=int, default=768, help='image feature dimension')
    parser.add_argument('--d_txt', type=int, default=768, help='text feature dimension')
    parser.add_argument('--d_cf', type=int, default=64, help='cf feature dimension')
    parser.add_argument('--attn_heads', type=int, default=4, help='number of attention heads in channel fusion')
    parser.add_argument('--bundle_pool_dropout', type=float, default=0.2, help='dropout rate in bundle pooling')
    parser.add_argument('--disentangle_weight', type=float, default=1, help='weight for disentanglement loss')    
    parser.add_argument('--align_weight', type=float, default=0.05, help='weight for alignment loss')
    parser.add_argument('--recon_weight', type=float, default=1.0, help='weight for reconstruction loss')
    parser.add_argument('--vq_weight', type=float, default=0.05, help='weight for vector quantization loss')
    parser.add_argument('--bundle_contrast_temp', type=float, default=0.1, help='temperature for bundle contrastive loss')
    parser.add_argument('--dropout_prob', type=float, default=0.2, help='dropout probability')
    parser.add_argument('--bn', action='store_true', help='use batch normalization')
    parser.add_argument('--loss_type', type=str, default="mse", help='loss type: mse or bce')
    parser.add_argument('--squant_loss_weight', type=float, default=1.0, help='weight of quantization loss')
    parser.add_argument('--kmeans_init', action='store_true', help='use kmeans to initialize the codebook')
    parser.add_argument('--kmeans_iters', type=int, default=10, help='number of kmeans iterations')
    # parser.add_argument('--sk_epsilons', type=float, nargs='+', default=[0.1,0.01,0.001], help='epsilons for sinkhorn algorithm')
    # parser.add_argument('--sk_iters', type=int, default=3, help='iterations for sinkhorn algorithm')
    parser.add_argument('--beta', type=float, default=0.25, help='beta for commitment loss')
    # parser.add_argument('--alpha', type=float, default=1.0, help='alpha for embedding loss')
    parser.add_argument('--batch_size', type=int, default=1024, help='batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers for data loading')
    parser.add_argument('--epochs', type=int, default=10000, help='number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='weight decay')
    parser.add_argument('--val_epoch', type=int, default=2, help='number of epochs between validations')
    parser.add_argument('--vq_epoch', type=int, default=2000)
    parser.add_argument('--ckpt_dir', type=str, default="./vq/poly/", help='directory to save checkpoints')
    parser.add_argument("--item_augment", default="FN", type=str,
                        help="NA (No Augmentation), FD (Factor-wise Dropout), FN (Factor-wise Noise), MD (Modality-wise Noise)")
    parser.add_argument("--bundle_ratio", default=0.5, type=float,
                        help="the ratio of reserved items in a bundle, [0, 0.25, 0,5, 0.75, 1, 1.25, 1.5, 1.75, 2]")
    parser.add_argument("--bundle_augment", default="IR",
                        type=str, help="ID (Item Dropout), IR (Item Replacement)")
    parser.add_argument("--dropout_rate", default=0.2,
                        type=float, help="item-level dropout")
    parser.add_argument("--noise_weight", default=0.02,
                        type=float, help="item-level noise")
    parser.add_argument("--cl_temp", default=0.5, type=float,
                        help="tau for item-level contrastive learning")
    parser.add_argument("--cl_alpha", default=2, type=float,
                        help="alpha for item-level contrastive learning")
    parser.add_argument("--bundle_cl_temp", default=0.01, type=float,
                        help="tau for bundle-level contrastive learning")
    parser.add_argument("--bundle_cl_alpha", default=0.5, type=float,
                        help="alpha for bundle-level contrastive learning")
    parser.add_argument("--attention", default='', type=str,
                        help="wether to use layernorm or w_v")
    parser.add_argument("--trans_layer", default=1, type=int,
                        help="the number of layers for layernorm")
    parser.add_argument("--num_token", default=200, type=int,
                        help="the number of tokens (items in the bundle)")



    return parser.parse_args()

class UnifiedKeyAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.aux_linear = nn.Linear(dim, dim)
        
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = torch.tensor(0.1)
        self.tanh = nn.Tanh()

    def forward(self, x, mask = None):
        """
        x: [B, L, D]
        """
        B, L, D = x.shape
        x = self.norm(x)
        if mask is None:
            mask = torch.zeros((B, L), dtype=torch.bool, device=x.device)
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        # sum / count
        query = masked_x.sum(dim=1) / (valid_mask.sum(dim=1, keepdim=True) + 1e-8)
        query = query.unsqueeze(1) # [B, 1, D]

        # 3. 计算 Key (统一逻辑)
        # 逻辑：先计算混合特征，再统一过 Tanh 约束数值范围
        # 初始时 alpha=0 -> keys = Tanh(x)，完美复现你大 Bundle 的最佳效果
        # 需要时 alpha!=0 -> keys = Tanh(Linear(x))，提供非线性能力
        
        mixed_feature = self.alpha*x + (1-self.alpha) * self.aux_linear(x)
        keys = self.tanh(mixed_feature)

        scores = torch.matmul(query, keys.transpose(-2, -1))
        scores = scores * self.scale
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded, -1e9)
        
        # 6. Softmax & Output
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, x)
        output = output.squeeze(1)
        
        return output
    
class SelfAttention(nn.Module):
    def __init__(self, conf, data={}):
        super().__init__()
        self.conf = {
            "dim": 64,
            "n_head": 1,
            "device": None,
            "w_v": False,
            "layernorm": False,
            "ffn": False,
            "residual": False,
            "dropout_ratio": 0,
        }

        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf["device"]

        self.w_q = nn.Linear(
            self.conf['dim'], self.conf['dim'], bias=False).to(self.device)
        self.w_k = nn.Linear(
            self.conf['dim'], self.conf['dim'], bias=False).to(self.device)

        if self.conf["w_v"]:
            self.w_v = nn.Linear(
                self.conf['dim'], self.conf['dim'], bias=False).to(self.device)

        self.ln = nn.LayerNorm(
            self.conf["dim"], eps=1e-9, elementwise_affine=False).to(self.device)

        self.dropout = nn.Dropout(self.conf['dropout_ratio'])

        if self.conf["ffn"]:
            self.ffn = nn.Sequential(OrderedDict([
                ('w1', nn.Linear(self.conf["dim"], self.conf["dim"]*2)),
                ('act1', nn.ReLU()),
                ('w2', nn.Linear(self.conf["dim"]*2,  self.conf["dim"])),
            ])).to(self.device)

    def multiHeadAttention(self, x, mask, dims):
        bs, heads, n_token, d = dims

        if self.conf['layernorm']:
            x = self.ln(x)

        q = self.w_q(x)
        k = self.w_k(x)

        if self.conf["w_v"]:
            v = self.w_v(x)
        else:
            v = x

        q = q.view(bs, n_token, heads, d//heads).transpose(2, 1)
        k = k.view(bs, n_token, heads, d//heads).transpose(2, 1)
        A = q.mul(d ** -0.5) @ k.transpose(-2, -1)

        att = A.masked_fill(mask.view(bs, 1, 1, n_token), -1e9)
        att = att.softmax(dim=-1)

        v = v.view(bs, n_token, heads, d//heads).transpose(2, 1)
        y = att @ v  # [bs, N_bundle, heads, n_token, d']

        y = y.transpose(2, 1).contiguous().view(bs, n_token, d)
        
        y += x if self.conf["residual"] else 0

        if self.conf["ffn"]:
            x = y
            if self.conf['layernorm']:
                x = self.ln(x)
            y = self.ffn(x)

            y += x if self.conf["residual"] else 0

        return y

    def forward(self, x, mask, dims):
        bs, heads, n_token, d = dims
        # print(x.shape)
        assert tuple(x.shape) == (bs, n_token, d)
        assert tuple(mask.shape) == (bs, 1, n_token)
        x = self.dropout(self.multiHeadAttention(x, mask, dims))

        return x

class TransformerEncoder(nn.Module):
    def __init__(self, conf):
        super(TransformerEncoder, self).__init__()
        self.conf = {
            "n_layer": 3,
            "dim": 64,
            "num_sequence": None,
            "num_token": 200,
            "n_head": 1,
            "dropout_ratio": 0,
            "data_path": None,
            "dataset": None,
            "layernorm": True,
            "ffn": False,
            "w_v": False,
            "residual": True,
            "device": None,
            "tag": ""
        }

        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf["device"]

        self.num_sequence = self.conf["num_sequence"]

        self.attn_encode = nn.ModuleList([SelfAttention(
            conf=self.conf
        ) for _ in range(self.conf["n_layer"])])
        
        self.dropout = nn.Dropout(p=self.conf["dropout_ratio"])

    def forward(self, x, mask = None):
        # x: [bs, n_token, d]
        # mask: [bs, n_token]
        bs = x.shape[0]
        bs, L, _  = x.shape
        if mask is None:
            mask = torch.zeros((bs, L), dtype=torch.bool, device=x.device)

        len = (~mask).sum(dim=-1).unsqueeze(-1)  # [bs, 1]
        mask = mask.unsqueeze(-2)  # [bs, 1, n_token]
        n_token = mask.shape[-1]

        dims = (
            bs,
            self.conf["n_head"],
            n_token,
            self.conf["dim"]
        )

        for layer in range(self.conf['n_layer']):
            x = self.attn_encode[layer](
                x,
                mask=mask,
                dims=dims
            )

        x = x.masked_fill(mask.view(bs, n_token, 1), 0)
        y = x.sum(-2) / (len + 1e-9)  # mean-pooling, [bs, n_token, d]

        return y.squeeze()  # [bs, d]

class MeanPooler(nn.Module):
    def __init__(self):
        super(MeanPooler, self).__init__()

    def forward(self, x, mask=None):
        # x: [B, N, D]
        B, N, D = x.shape
        if mask is not None:
            # mask: [B, N]，True 表示 padding
            # 将padding位置设为0
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
            valid_len = (~mask).sum(dim=1, keepdim=True).clamp(min=1)  # [B, 1]
        else:
            valid_len = torch.full((B, 1), N, dtype=x.dtype, device=x.device)

        # 对有效token做平均
        pooled = x.sum(dim=-2) / valid_len
        return pooled  # [B, D]
