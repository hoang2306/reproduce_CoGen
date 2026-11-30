import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from typing import Optional, Tuple
from torch import Tensor
from .utility import _orthogonalization_loss_4x4,init_weight, init_transformer_weights
from collections import OrderedDict
from .loss_ import CLUBInfoNCECritic, InfoNCECritic

class FactorDistangler(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.embedding_dim = dim
        self.critic_hidden_dim = dim
        self.critic_layers = 1
        self.query_common = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.GELU(),
            nn.Linear(self.embedding_dim, 1, bias=False)
        )
        init_transformer_weights(self.query_common)
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, txt, img, cf, valid_mask, mode):
        # [N, D]
        # 提取有效样本，N 为有效样本的数量
        txt_, img_, cf_ = txt[valid_mask], img[valid_mask], cf[valid_mask]
        
        # --- 1. Common Feature Extraction (仅在有效样本上进行) ---
        att_common = torch.cat([self.query_common(txt_), self.query_common(img_), self.query_common(cf_)], dim=-1)
        weight_common = self.softmax(att_common)
        
        # 计算共享嵌入
        common_embeds = weight_common[:, 0].unsqueeze(dim=1) * txt_ + weight_common[:, 1].unsqueeze(
            dim=1) * img_ + weight_common[:,2].unsqueeze(dim=1) * cf_
            
        # 计算特定嵌入 (Subtraction)
        text_specific = txt_ - common_embeds
        image_specific = img_ - common_embeds
        cf_specific = cf_ - common_embeds

        # --- 2. 核心修改：将计算结果填充回原始 Batch 大小的零矩阵 ---
        
        # 初始化与原始输入形状相同的零矩阵
        device = txt.device
        common_full = torch.zeros_like(txt, device=device)
        text_spec_full = torch.zeros_like(txt, device=device)
        image_spec_full = torch.zeros_like(txt, device=device)
        cf_spec_full = torch.zeros_like(txt, device=device)
        
        # 使用 mask 将计算出的嵌入赋值到对应的位置
        common_full[valid_mask] = common_embeds
        text_spec_full[valid_mask] = text_specific
        image_spec_full[valid_mask] = image_specific
        cf_spec_full[valid_mask] = cf_specific

        return common_full, text_spec_full, image_spec_full, cf_spec_full



class MultiModalDiscreteEncoder(nn.Module):
    def __init__(self,args, features: torch.Tensor = None):
        super().__init__()
        self.K = len(args.num_emb_list)  # number of channels
        self.Dc = args.e_dim      # channel dimension
        
        self.content_feature, self.text_feature, self.cf_feature = features
        d_cf = self.cf_feature.size(1)
        self.embedding_size = d_cf  # cross-feature dimension

        self.padding_idx = self.content_feature.shape[0]
        self.content_feature = F.normalize(self.content_feature, dim=-1)
        self.text_feature = F.normalize(self.text_feature, dim=-1)
        self.cf_feature = F.normalize(self.cf_feature, dim=-1)
        pad_c = nn.Parameter(torch.zeros(1, self.content_feature.size(1))).to(self.content_feature.device)
        pad_t = nn.Parameter(torch.zeros(1, self.text_feature.size(1))).to(self.text_feature.device)
        pad_cf = nn.Parameter(torch.zeros(1, self.cf_feature.size(1))).to(self.cf_feature.device)

        self.content_feature = nn.Parameter(
            torch.cat([self.content_feature, pad_c], dim=0)
        )
        self.text_feature = nn.Parameter(
            torch.cat([self.text_feature, pad_t], dim=0)
        )
        self.cf_feature = nn.Parameter(
            torch.cat([self.cf_feature, pad_cf], dim=0)
        )

        def dense(shape_1):
            module = nn.Sequential(OrderedDict([
                ('w1', nn.Linear(shape_1, 256)),
                ('act2', nn.GELU()),
                ('w3', nn.Linear(256, 64)),
            ]))

            for m in module:
                init_weight(m)
            return module
        print(self.text_feature.size(1), self.content_feature.size(1))
        self.txt_proj = dense(self.text_feature.size(1))
        self.img_proj = dense(self.content_feature.size(1))
        self.cf_transformation = nn.Sequential(
            nn.GELU()
        )
        init_transformer_weights(self.cf_transformation)
        self.distangler = FactorDistangler(dim = d_cf, out_dim=d_cf)
        

    def forward(self, seq_full, all=False):
        if all :
            return self.forward_all()
        B, L = seq_full.shape
        N = B*L
        mask = (seq_full == self.padding_idx)
        valid_mask = ~mask                     # (B, L)
        valid_mask_flat = valid_mask.view(N)   # (N,)
        # print(self.text_feature[seq_full].shape)
        txt_ = self.txt_proj(self.text_feature[seq_full])  # (B, L, D_cf)
        img_ = self.img_proj(self.content_feature[seq_full])  # (B, L, D_cf)
        cf = self.cf_transformation(self.cf_feature[seq_full])  # (B, L, D_cf)
        txt_ = txt_.view(N, -1)  # (B*L, D_cf)
        img_ = img_.view(N, -1)
        cf = cf.view(N, -1)

        z_shared_sub, z_txt_sub, z_img_sub, z_cf_sub = self.distangler(txt_, img_, cf, valid_mask_flat,"train")
        fused = torch.stack([z_shared_sub, z_txt_sub, z_img_sub, z_cf_sub], dim=-2)
        vq_loss = torch.tensor(0.0, device=self.content_feature.device)
        rec_loss  = torch.tensor(0.0, device=self.content_feature.device)
        quantized = fused.view(B,L,self.K, self.Dc)
        return quantized

    def forward_all(self):
        features = []
        t_feature = self.txt_proj(self.text_feature)
        c_feature = self.img_proj(self.content_feature)
        cf_feature = self.cf_transformation(self.cf_feature)
        features.append(t_feature[:-1])
        features.append(c_feature[:-1])
        features.append(cf_feature[:-1])
        features = torch.stack(features, dim=-2)  #(n_items, 3, d_cf)
        N, M, D = features.shape
        valid_mask_flat = torch.ones(N, dtype=torch.bool, device=features.device)
        z_shared_sub, z_txt_sub, z_img_sub, z_cf_sub = self.distangler(features[:,0,:], features[:,1,:], features[:,2,:], valid_mask_flat, "no_train")
        fused = torch.stack([z_shared_sub, z_txt_sub, z_img_sub, z_cf_sub], dim=-2)
        return fused
    
