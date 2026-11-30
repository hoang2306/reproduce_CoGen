import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.init as init
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List
from typing import OrderedDict

eps = 1e-9

def l2norm(x, dim=-1, eps=1e-12):
    return F.normalize(x, p=2, dim=dim, eps=eps)

class L2NormalizationLayer(nn.Module):
    def __init__(self, dim=-1, eps=1e-12) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x) -> Tensor:
        return l2norm(x, dim=self.dim, eps=self.eps)

def init_weight(m):
    """
    初始化 nn.Module 中的权重和偏置。
    适用于 nn.Linear 层。
    """
    if isinstance(m, nn.Linear):
        # 对于线性层，使用 Kaiming Uniform 初始化 (适用于 ReLU, GELU)
        init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            # 偏置初始化为 0
            init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        # LayerNorm 的参数初始化
        if m.weight is not None:
            init.constant_(m.weight, 1)
        if m.bias is not None:
            init.constant_(m.bias, 0)

def init_transformer_weights(module):
    """
    递归地对模块应用权重初始化。
    """
    for m in module.modules():
        init_weight(m)
    # 对于 nn.MultiheadAttention，PyTorch 内部通常有默认初始化，但我们确保其子线性层被 Kaiming 初始化。
    if isinstance(module, nn.MultiheadAttention):
        # 确保 MultiheadAttention 内部的投影层被初始化 (init_weight 已经处理)
        pass
# def init_weight(m):
#     """
#     初始化 nn.Module 中的权重和偏置。
#     适用于 nn.Linear 层。
#     """
#     if isinstance(m, nn.Linear):
#         # 对于线性层，使用 Kaiming Uniform 初始化 (适用于 ReLU, GELU)
#         init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
#         if m.bias is not None:
#             # 偏置初始化为 0
#             init.constant_(m.bias, 0)
#     elif isinstance(m, nn.LayerNorm):
#         # LayerNorm 的参数初始化
#         if m.weight is not None:
#             init.constant_(m.weight, 1)
#         if m.bias is not None:
#             init.constant_(m.bias, 0)

class SharedAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        init.normal_(self.query, mean=0.0, std=dim**-0.5)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        init_weight(self.attn)

    def forward(self, v, l, a):
        # 拼成序列
        x = torch.stack([v, l, a], dim=1)  # (B, 3, D)
        B = x.size(0)
        q = self.query.expand(B, -1, -1)  # (B, 1, D)
        # cross-attention: q attends to [v,l,a]
        shared, _ = self.attn(q, x, x)
        return shared.squeeze(1)  # (B, D)


def add_unique_index(all_ids: torch.Tensor):
        """
        对重复的离散ID添加唯一索引维度
        all_ids: [N, K]
        return: [N, K+1]
        """
        # 转为tuple方便哈希
        id_tuples = [tuple(x.tolist()) for x in all_ids]
        id_to_count = {}
        unique_ids = []

        for item_id in id_tuples:
            count = id_to_count.get(item_id, 0)
            unique_ids.append(list(item_id) + [count])
            id_to_count[item_id] = count + 1

        return torch.tensor(unique_ids, dtype=torch.long)


class SublayerConnection(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.conf = {
            "dim": 64,
            "residual": False,
            "layernorm": False,
            "dropout": 0,
            "device": None
        }

        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf['device']
        self.ln = nn.LayerNorm(
            self.conf["dim"], eps=eps, elementwise_affine=False).to(self.device)
        self.dropout = nn.Dropout(self.conf['dropout'])

    def forward(self, x, sublayer):
        if self.conf['layernorm']:
            x = self.ln(x)
        y = self.dropout(sublayer(x))
        y += x if self.conf["residual"] else 0
        return y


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
            self.conf["dim"], eps=eps, elementwise_affine=False).to(self.device)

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
            "residual": False ,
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

    def forward(self, x, mask=None):
        # x: [bs, n_token, d]
        # mask: [bs, n_token]
        bs, n_token, d = x.shape
        if mask is None:
            mask = torch.zeros(bs, n_token, dtype=torch.bool, device=x.device)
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
        y = x.sum(-2) / (len + eps)  # mean-pooling, [bs, d]

        return y.squeeze()  # [bs, d]
        # if x.dim() == 4:
        #     B, L, K, D = x.shape

        #     # 合并 B、L，对每个位置的 K token 做 self-attention
        #     x = x.reshape(B * L, K, D)

        #     # 模拟 attention 输入参数
        #     dims = (B * L, self.conf["n_head"], K, self.conf["dim"])
        #     fake_mask = torch.zeros(B * L, 1, K, device=x.device).bool()

        #     for layer in range(self.conf["n_layer"]):
        #         x = self.attn_encode[layer](x, mask=fake_mask, dims=dims)

        #     # attention 后得到 [B*L, K, D]，聚合成一个向量
        #     # 原代码对 L 做 attention 后也是保留所有 token；外部 sum pooling
        #     # 所以这里做一样的事：sum pooling
        #     x = x.sum(1)                     # [B*L, D]

        #     # reshape 回去
        #     x = x.reshape(B, L, D)           # [B, L, D]
        #     return x
        #     # 注意：到此为止只是对 K 做 attention，下面继续对 L 维做你的原始 encoder
        #     # 现在 x 就和原始输入一样了 → [B, L, D]
        #     # 继续走下面的 CASE B

        # # ========================================================
        # # CASE B: 输入是 [B, L, D] ——> 原逻辑
        # # ========================================================
        # elif x.dim() == 3:
        #     B, L, D = x.shape
        #     if mask is not None:
        #         # 原代码的 mask 逻辑
        #         len_valid = (~mask).sum(dim=-1).unsqueeze(-1)
        #         mask2 = mask.unsqueeze(-2)  # [B,1,L]
        #     else:
        #         len_valid = None
        #         mask2 = torch.zeros(B, 1, L, device=x.device).bool()

        #     dims = (B, self.conf["n_head"], L, self.conf["dim"])

        #     for layer in range(self.conf["n_layer"]):
        #         x = self.attn_encode[layer](x, mask=mask2, dims=dims)

        #     # mean pooling（原代码是 mean）
        #     if mask is not None:
        #         x = x.masked_fill(mask.unsqueeze(-1), 0)
        #         x = x.sum(1) / (len_valid + eps)
        #     else:
        #         x = x.mean(1)

        #     return x  # [B, D]

        # else:
        #     raise ValueError(f"Unsupported input shape {x.shape}")

class MeanPooler(nn.Module):
    def __init__(self):
        super(MeanPooler, self).__init__()

    def forward(self, x, mask=None):
        # x: [B, N, D]
        if mask is not None:
            # mask: [B, N]，True 表示 padding
            # 将padding位置设为0
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
            valid_len = (~mask).sum(dim=-2, keepdim=True).clamp(min=1)
        else:
            valid_len = x.shape[1]

        # 对有效token做平均
        pooled = x.sum(dim=-2) / valid_len
        return pooled  # [B, D]

class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse
    
@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    Q = torch.exp(-distances / epsilon)

    B = Q.shape[0] # number of samples to assign
    K = Q.shape[1] # how many centroids per block (usually set to 256)

    # make the matrix sums to 1
    sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    Q /= sum_Q
    # print(Q.sum())
    for it in range(sinkhorn_iterations):

        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= B

        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= K


    Q *= B # the colomns must sum to 1 so that Q is an assignment
    return Q

def _orthogonalization_loss_4x4(shared_f, t_f, i_f, c_f, temp: float = 0.1) -> torch.Tensor:
    """
    计算基于 Softmax 的批次平均 4x4 正交化损失。
    目标：对每个样本，最大化其四个因子之间的对角线相似度。

    Args:
        shared_f, t_f, i_f, c_f: 有效样本的特征，形状为 (N_valid, D)。
        temp: 温度参数。

    Returns:
        正交化损失的平均值 L_ortho。
    """
    
    # 1. 堆叠所有因子：factors -> (N_valid, K=4, D)
    factors = torch.stack([shared_f, t_f, i_f, c_f], dim=1) 
    N, K, D = factors.shape  # N=N_valid, K=4
    device = factors.device

    # 2. 对所有因子进行 L2 归一化 (N, K, D)
    factors_norm = F.normalize(factors, dim=-1)

    # 3. 计算批次级的相似度矩阵 S: (N_valid, K, K)
    # S[n, k1, k2] = f_k1^n @ f_k2^n (同一 Item 内部的因子相似度)
    # 使用 einsum 简化矩阵乘法：
    S = torch.einsum('nkd,nmd->nkm', factors_norm, factors_norm) / temp

    # 4. 对 K 维度进行 Softmax，得到概率 P: (N_valid, K, K)
    # 对 S 的最后一维 (列) 做 Softmax，确保每一行 (查询因子) 的概率和为 1
    P = F.softmax(S, dim=-1) # Softmax over K (columns)

    # 5. 提取对角线概率 P[n, k, k]
    # 对角线是正样本（f_k 与 f_k）的概率
    # 使用 arange 索引对角线元素
    diag_indices = torch.arange(K, device=device)
    
    # P_diag: (N_valid, K)
    P_diag = P[:, diag_indices, diag_indices] 

    # 6. 计算损失：Negative Log Likelihood (NLL)
    # L_n = - (1/K) * sum_k log(P_diag[n, k])
    # 为了数值稳定，通常使用 log_softmax 后再取负数
    log_P = F.log_softmax(S, dim=-1)
    
    # log_P_diag: (N_valid, K)
    log_P_diag = log_P[:, diag_indices, diag_indices]

    # 7. 损失求平均
    # 对所有 N_valid * K 个正样本的 NLL 求平均
    L_ortho = -log_P_diag.mean()

    return L_ortho

class MLPLayers(nn.Module):

    def __init__(
        self, layers, dropout=0.0, activation="relu", bn=False
    ):
        super(MLPLayers, self).__init__()
        self.layers = layers
        self.dropout = dropout
        self.activation = activation
        self.use_bn = bn

        mlp_modules = []
        for idx, (input_size, output_size) in enumerate(
            zip(self.layers[:-1], self.layers[1:])
        ):
            mlp_modules.append(nn.Dropout(p=self.dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))
            if self.use_bn:
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))
            activation_func = activation = nn.ReLU()
            if activation_func is not None and idx != (len(self.layers)-2):
                mlp_modules.append(activation_func)

        self.mlp_layers = nn.Sequential(*mlp_modules)
        self.apply(self.init_weights)

    def init_weights(self, module):
        # We just initialize the module with normal distribution as the paper said
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature):
        return self.mlp_layers(input_feature)
    
def recon_loss_function(recon_x, x):
    negLogLike = torch.sum(F.log_softmax(recon_x, 1) * x, -1) / x.sum(dim=-1)
    negLogLike = -torch.mean(negLogLike)
    return negLogLike

infonce_criterion = nn.CrossEntropyLoss()


# def cl_loss_function(a, b, temp=0.2):
#     a = nn.functional.normalize(a, dim=-1)
#     b = nn.functional.normalize(b, dim=-1)
#     logits = torch.mm(a, b.T)
#     logits /= temp
#     labels = torch.arange(a.shape[0]).to(a.device)
#     return infonce_criterion(logits, labels)
def cl_loss_function(a, b, temp=0.2): 
    # a = nn.functional.normalize(a, dim=-1) 
    # b = nn.functional.normalize(b, dim=-1) 
    # logits = torch.mm(a, b.T) 
    # logits /= temp 
    # labels = torch.arange(a.shape[0]).to(a.device) 
    # return infonce_criterion(logits, labels) 
    N, K, D = a.shape 
    total_loss = 0.0 
    for k in range(K): 
        # 取出第 k 个通道 
        a_k = F.normalize(a[:, k, :], dim=-1) 
        b_k = F.normalize(b[:, k, :], dim=-1) 
        # 相似度矩阵 
        logits = torch.mm(a_k, b_k.T) / temp 
        # 标签 
        labels = torch.arange(N, device=a.device) 
        # InfoNCE 损失 
        loss_k = infonce_criterion(logits, labels) 
        total_loss += loss_k 
    # 平均每个通道的损失 
    return total_loss / K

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

class DeepSetPooler(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim) # 关键：修复 MeanPool 造成的模长缩放问题

    def forward(self, x, mask):
        # 1. Mean Pooling
        x = self.norm(x)
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        sum_x = masked_x.sum(dim=1)
        len_x = valid_mask.sum(dim=1, keepdim=True) + 1e-8
        mean_emb = sum_x / len_x
        
        return mean_emb
    
class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse
    
@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    Q = torch.exp(-distances / epsilon)

    B = Q.shape[0] # number of samples to assign
    K = Q.shape[1] # how many centroids per block (usually set to 256)

    # make the matrix sums to 1
    sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    Q /= sum_Q
    # print(Q.sum())
    for it in range(sinkhorn_iterations):

        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= B

        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= K


    Q *= B # the colomns must sum to 1 so that Q is an assignment
    return Q

def _orthogonalization_loss_4x4(shared_f, t_f, i_f, c_f, temp: float = 0.1) -> torch.Tensor:
    """
    计算基于 Softmax 的批次平均 4x4 正交化损失。
    目标：对每个样本，最大化其四个因子之间的对角线相似度。

    Args:
        shared_f, t_f, i_f, c_f: 有效样本的特征，形状为 (N_valid, D)。
        temp: 温度参数。

    Returns:
        正交化损失的平均值 L_ortho。
    """
    
    # 1. 堆叠所有因子：factors -> (N_valid, K=4, D)
    factors = torch.stack([shared_f, t_f, i_f, c_f], dim=1) 
    N, K, D = factors.shape  # N=N_valid, K=4
    device = factors.device

    # 2. 对所有因子进行 L2 归一化 (N, K, D)
    factors_norm = F.normalize(factors, dim=-1)

    # 3. 计算批次级的相似度矩阵 S: (N_valid, K, K)
    # S[n, k1, k2] = f_k1^n @ f_k2^n (同一 Item 内部的因子相似度)
    # 使用 einsum 简化矩阵乘法：
    S = torch.einsum('nkd,nmd->nkm', factors_norm, factors_norm) / temp

    # 4. 对 K 维度进行 Softmax，得到概率 P: (N_valid, K, K)
    # 对 S 的最后一维 (列) 做 Softmax，确保每一行 (查询因子) 的概率和为 1
    P = F.softmax(S, dim=-1) # Softmax over K (columns)

    # 5. 提取对角线概率 P[n, k, k]
    # 对角线是正样本（f_k 与 f_k）的概率
    # 使用 arange 索引对角线元素
    diag_indices = torch.arange(K, device=device)
    
    # P_diag: (N_valid, K)
    P_diag = P[:, diag_indices, diag_indices] 

    # 6. 计算损失：Negative Log Likelihood (NLL)
    # L_n = - (1/K) * sum_k log(P_diag[n, k])
    # 为了数值稳定，通常使用 log_softmax 后再取负数
    log_P = F.log_softmax(S, dim=-1)
    
    # log_P_diag: (N_valid, K)
    log_P_diag = log_P[:, diag_indices, diag_indices]

    # 7. 损失求平均
    # 对所有 N_valid * K 个正样本的 NLL 求平均
    L_ortho = -log_P_diag.mean()

    return L_ortho

class MLPLayers(nn.Module):

    def __init__(
        self, layers, dropout=0.0, activation="relu", bn=False
    ):
        super(MLPLayers, self).__init__()
        self.layers = layers
        self.dropout = dropout
        self.activation = activation
        self.use_bn = bn

        mlp_modules = []
        for idx, (input_size, output_size) in enumerate(
            zip(self.layers[:-1], self.layers[1:])
        ):
            mlp_modules.append(nn.Dropout(p=self.dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))
            if self.use_bn:
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))
            activation_func = activation = nn.ReLU()
            if activation_func is not None and idx != (len(self.layers)-2):
                mlp_modules.append(activation_func)

        self.mlp_layers = nn.Sequential(*mlp_modules)
        self.apply(self.init_weights)

    def init_weights(self, module):
        # We just initialize the module with normal distribution as the paper said
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature):
        return self.mlp_layers(input_feature)
    
def recon_loss_function(recon_x, x):
    negLogLike = torch.sum(F.log_softmax(recon_x, 1) * x, -1) / x.sum(dim=-1)
    negLogLike = -torch.mean(negLogLike)
    return negLogLike

infonce_criterion = nn.CrossEntropyLoss()


# def cl_loss_function(a, b, temp=0.2):
#     a = nn.functional.normalize(a, dim=-1)
#     b = nn.functional.normalize(b, dim=-1)
#     logits = torch.mm(a, b.T)
#     logits /= temp
#     labels = torch.arange(a.shape[0]).to(a.device)
#     return infonce_criterion(logits, labels)
def cl_loss_function(a, b, temp=0.2): 
    N, K, D = a.shape 
    total_loss = 0.0 
    for k in range(K): 
        # 取出第 k 个通道 
        a_k = F.normalize(a[:, k, :], dim=-1) 
        b_k = F.normalize(b[:, k, :], dim=-1) 
        # 相似度矩阵 
        logits = torch.mm(a_k, b_k.T) / temp 
        # 标签 
        labels = torch.arange(N, device=a.device) 
        # InfoNCE 损失 
        loss_k = infonce_criterion(logits, labels) 
        total_loss += loss_k 
    # 平均每个通道的损失 
    return total_loss / K


class GlobalQueryAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        self.query_vector = nn.Parameter(torch.randn(1, 1, dim))

        self.scale = dim ** -0.5
        
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        """
        x: [B, L, D] (Batch, Length, Dim)
        mask: [B, L] (True 表示是 padding，需要忽略)
        """
        B, L, D = x.shape
        x = self.norm(x)
        # keys = self.key_layer(x)
        
        # --- 2. 计算权重 (Score Calculation) ---
        # Query 向量扩充到 batch 大小: [1, 1, D] -> [B, 1, D]
        query = self.query_vector.expand(B, 1, -1)
        
        # 点积 (Dot Product)
        # [B, 1, D] @ [B, D, L] -> [B, 1, L]
        # 这里的 transpose(-2, -1) 把 keys 变成了 [B, D, L]
        # scores = torch.matmul(query, keys.transpose(-2, -1))
        scores = torch.matmul(query, x.transpose(-2, -1))
        scores = scores * self.scale # 缩放
        
        # 此时 scores 的形状是 [B, 1, L]，也就是每个 batch 每个 item 的分数
        
        # --- 3. Mask 处理 (非常重要) ---
        # 把 padding 的位置分数设为负无穷大，Softmax 后权重为 0
        if mask is not None:
            # mask 是 [B, L]，我们需要 [B, 1, L]
            mask_expanded = mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded, -1e9)
        
        # --- 4. Softmax 归一化 ---
        # 对长度维度 (dim=-1) 做 Softmax
        attn_weights = F.softmax(scores, dim=-1) # [B, 1, L]
        
        # --- 5. 加权求和 ---
        # 权重乘回原始的 x
        # [B, 1, L] @ [B, L, D] -> [B, 1, D]
        output = torch.matmul(attn_weights, x)
        output = output.squeeze(1) # [B, D]
        
        # 归一化输出
        # output = self.norm(output)
        
        return output
    
class   MeanInitializedQueryAttention(nn.Module):
    def __init__(self, dim, lln=True):
        super().__init__()
        self.dim = dim
        self.lln = lln
        self.key_layer = nn.Sequential(
            nn.Linear(dim, dim) if self.lln else nn.Identity(),
            # nn.Tanh()
        )
        self.scale = dim ** -0.5
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        """
        x: [B, L, D] (Batch, Length, Dim)
        mask: [B, L] (True 表示是 padding，需要忽略)
        """
        B, L, D = x.shape
        
        x = self.norm(x)
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        query = masked_x.sum(dim=1) / (valid_mask.sum(dim=1, keepdim=True) + 1e-8)
        query = query.unsqueeze(1)

        keys = self.key_layer(x)
        scores = torch.matmul(query, keys.transpose(-2, -1))
        scores = scores * self.scale
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        
        output = torch.matmul(attn_weights, x)
        output = output.squeeze(1)        
        return output
    
class AdaptiveBundleEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5
        
        # --- 1. Attention 分支组件 ---
        # 既然输入是 VQ 后的离散特征，做一个线性映射增加非线性能力是必要的
        self.key_layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh()
        )
        # Query 变换 (可选，为了让 Mean 和 Key 空间对齐)
        self.query_layer = nn.Linear(dim, dim, bias=False)

        # --- 2. 核心组件：自适应门控 ---
        # 初始化为 0，意味着初始状态下 Output = MeanPool
        # 这是一个可学习的标量，针对整个数据集学习一个全局系数
        self.gate = nn.Parameter(torch.tensor(0.0))
        
        # --- 3. 归一化 (来自 DeepSetPooler 的思路) ---
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        """
        x: [B, L, D]
        mask: [B, L] (True is padding)
        """
        B, L, D = x.shape
        x = self.norm(x)
        # =======================================================
        # Path A: Mean Pooling (The Foundation / DeepSetPooler)
        # =======================================================
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        # 防止除 0
        mean_emb = masked_x.sum(dim=1) / (valid_mask.sum(dim=1, keepdim=True) + 1e-9)
        # Mean Emb: [B, D]

        # =======================================================
        # Path B: Mean-Initialized Query Attention
        # =======================================================
        # 1. 准备 Query (基于 Mean) 和 Key
        # Query: [B, 1, D]
        q = self.query_layer(mean_emb).unsqueeze(1)
        # Key: [B, L, D]
        k = self.key_layer(x)
        
        # 2. 计算 Score
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # 3. Mask
        if mask is not None:
            mask_expanded = mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded, -1e9)
        
        # 4. Weighted Sum
        attn_weights = F.softmax(scores, dim=-1) # [B, 1, L]
        # 对原始 x 加权
        attn_out = torch.matmul(attn_weights, x).squeeze(1) # [B, D]
        
        # =======================================================
        # Fusion: Adaptive Residual Connection
        # =======================================================
        # 核心公式: Out = Mean + gate * Attention
        # 初始时 gate=0，相当于纯 MeanPool。如果 Attention 有用，gate 会变大。
        
        # 使用 sigmoid 还是直接乘系数？
        # 直接乘系数 (scalar) 更灵活，可以是负数（虽然一般不需要）。
        # 这里为了稳定，我们稍微限制一下范围，或者直接用 Parameter
        
        fused = mean_emb + self.gate * attn_out
        
        # =======================================================
        # Final Norm (Post-Norm)
        # =======================================================
        # output = self.norm(fused)
        
        return fused
    
class AdaptiveInitializedQueryAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.nonlinear_key = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh()
        )
        
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = torch.tensor(0.1)

    def forward(self, x, mask):
        B, L, D = x.shape 

        x = self.norm(x)
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        query = masked_x.sum(dim=1) / (valid_mask.sum(dim=1, keepdim=True) + 1e-8)
        query = query.unsqueeze(1) # [B, 1, D]

        k_nonlinear = self.nonlinear_key(x)
        keys = self.alpha * x + (1 - self.alpha) * k_nonlinear

        scores = torch.matmul(query, keys.transpose(-2, -1))
        scores = scores * self.scale
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        
        output = torch.matmul(attn_weights, x)
        output = output.squeeze(1)
        
        return output
    
class UnifiedKeyAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.aux_linear = nn.Linear(dim, dim)
        
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = torch.tensor(0.9)
        self.tanh = nn.Tanh()

    def forward(self, x, mask):
        """
        x: [B, L, D]
        """
        B, L, D = x.shape
        x = self.norm(x)
        
        valid_mask = ~mask
        masked_x = x * valid_mask.unsqueeze(-1)
        # sum / count
        query = masked_x.sum(dim=1) / (valid_mask.sum(dim=1, keepdim=True) + 1e-8)
        query = query.unsqueeze(1) # [B, 1, D]

        # 3. 计算 Key (统一逻辑)
        # 逻辑：先计算混合特征，再统一过 Tanh 约束数值范围
        # 初始时 alpha=0 -> keys = Tanh(x)，完美复现你大 Bundle 的最佳效果
        # 需要时 alpha!=0 -> keys = Tanh(Linear(x))，提供非线性能力
        
        mixed_feature = x + self.alpha * self.aux_linear(x)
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
    
class UnifiedBundleEncoder(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.dim = conf["dim"]
        self.device = conf["device"]
        # self.dataset_type = conf.get("dataset", "small") # 可选：用于调试
        
        # 1. 基础 DeepSet 部分 (用于稳定的大 Bundle)
        # DeepSet 的核心是先 Norm 再 Pool 或者 Pool 后 Norm，
        # 为了 RQ 稳定性，建议 Pool 之前对 Item Embedding 做一次 Norm
        self.input_norm = nn.LayerNorm(self.dim)

        # 2. Transformer 部分 (用于精细的小 Bundle)
        # 强制使用 Pre-Norm 结构 (Layernorm 在 Attention 之前)，训练更稳定
        self.transformer = TransformerEncoder(conf)
        
        # 3. 融合门控 (可选，也可以直接相加)
        # 初始化为较小的值，让训练初期更偏向 DeepSet 的稳定性
        self.alpha = torch.tensor(0.1)
        
        # 4. 最终输出 Norm (关键！RQ-VAE 对特征幅度非常敏感)
        # self.final_norm = nn.LayerNorm(self.dim)

    def forward(self, x, mask=None):
        """
        x: [bs, n_token, dim]
        mask: [bs, n_token] (True 为 padding)
        """
        if mask is None:
            mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
            mask = mask.to(x.device)
        # --- 分支 A: Stable DeepSet Path (基准) ---
        # 这一路保证在大 Bundle 下梯度能直接流回 Item Embedding
        x_norm = self.input_norm(x)
        deepset_emb = self.masked_mean_pooling(x_norm, mask)

        # --- 分支 B: Contextual Transformer Path (精细化) ---
        # Transformer 提取 Item 间的交互信息
        # 注意：这里的 TransformerEncoder 需要返回序列 [bs, n_token, dim]，而不是直接 Pool 后的结果
        # 我会对下面的 TransformerEncoder 做微调以支持此操作
        ctx_seq = self.transformer(x, mask, return_sequence=True) 
        # transformer_emb = self.masked_mean_pooling(ctx_seq, mask)

        # --- 融合 ---
        # 类似于 ResNet: y = x + f(x)
        # DeepSet 是 x (Identity), Transformer 是 f(x) (Residual)
        combined_emb = self.alpha * deepset_emb + (1-self.alpha) * ctx_seq
        
        # --- 最终归一化 ---
        # output = self.final_norm(combined_emb)

        return combined_emb

    def masked_mean_pooling(self, x, mask):
        """
        x: [bs, n, d]
        mask: [bs, n] (True is padding)
        """
        valid_mask = ~mask  # [bs, n] (True is valid)
        # 将 padding 位置置为 0
        x_masked = x * valid_mask.unsqueeze(-1).float()
        
        sum_x = x_masked.sum(dim=1) # [bs, d]
        # 计算长度，防止除 0
        len_x = valid_mask.sum(dim=1, keepdim=True).float() + 1e-8
        
        return sum_x / len_x