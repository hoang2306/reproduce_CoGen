import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.utils.data import DataLoader
from typing import Optional, Tuple
from torch import Tensor
from .utility import init_weight, TransformerEncoder, recon_loss_function, cl_loss_function,init_transformer_weights
from .distangle import MultiModalDiscreteEncoder

class DMBR(nn.Module):
    def __init__(self, args, device,features: torch.Tensor = None):
        super().__init__()
        self.kmeans_init = False
        self.num_items = features[0].shape[0]
        self.device = device
        self.encoder = MultiModalDiscreteEncoder(args, features)
        self.decoder = MultiModalDiscreteEncoder(args, features)
        d_cf = features[2].shape[1]
        self.embedding_size = d_cf
        self.cl_alpha = args.cl_alpha
        self.cl_temp = args.cl_temp
        self.bundle_augmentation = args.bundle_augment
        self.bundle_pool = nn.ModuleList([TransformerEncoder(conf={"n_layer": 1,"dim": 64,"num_token": 100,"device": self.device, "residual": args.residual}) for _ in range(4)])
        self.K = len(args.num_emb_list) # 假设 K=4 (共享 + 3 个模态特定)


    def forward(self, batch, use_vq = False):
        idx, full, seq_full, modify, seq_modify = batch
        mask = (seq_full == self.num_items)
        feat_bundle_view = self.encoder(seq_full)  # [B, L, K, D] 
        B,L,K,Dc = feat_bundle_view.shape
        vq_loss = torch.tensor(0).to(self.device)   
        if use_vq:
            feat_bundle_view,_,vq_loss = self.quantize(feat_bundle_view.view(B*L,K,Dc), mask)
            feat_bundle_view = feat_bundle_view.view(B,L,K,Dc)

        bundle_feature_per_channel = []
        for k in range(self.K):
            feat_k = feat_bundle_view[:, :, k, :] 
            pooled_k = self.bundle_pool[k](feat_k, mask) 
            bundle_feature_per_channel.append(pooled_k)
        bundle_feature = torch.stack(bundle_feature_per_channel, dim=1)  # (B, K, Dc)
        feat_retrival_view = self.decoder.forward_all()  # (N_items, K, Dc)
        logits_per_channel = torch.einsum("bkd,nkd->bkn", bundle_feature, feat_retrival_view)
        logits = logits_per_channel.sum(dim=1)  # (B, N) 
        loss = recon_loss_function(logits, full)  # L_main
        bundle_loss = torch.tensor(0).to(self.device)
        if self.cl_alpha > 0:
            feat_bundle_view2 = self.encoder(seq_modify) 
            mask2 = (seq_modify == self.num_items)
            B,L,K,Dc = feat_bundle_view2.shape
            bundle_feature_per_channel2 = []
            for k in range(self.K):
                feat_k2 = feat_bundle_view2[:, :, k, :] 
                pooled_k2 = self.bundle_pool[k](feat_k2, mask2) 
                bundle_feature_per_channel2.append(pooled_k2)
            bundle_feature2 = torch.stack(bundle_feature_per_channel2, dim=1)  # (B, K, Dc)
            bundle_loss = self.cl_alpha * cl_loss_function(
                bundle_feature, bundle_feature2, self.cl_temp)
        return loss + bundle_loss + vq_loss, loss, bundle_loss, vq_loss

    @torch.no_grad()
    def evaluate(self,_,batch, use_vq = False):
        idx, x, seq_x = batch
        mask = (seq_x == self.num_items)
        feat_bundle_view = self.encoder(seq_x)
        B, L, K, Dc = feat_bundle_view.shape
        if use_vq:
            feat_bundle_view,_,_ = self.quantize(feat_bundle_view.view(B*L,K,Dc), mask)
            feat_bundle_view = feat_bundle_view.view(B,L,K,Dc)

        bundle_feature_per_channel = []
        for k in range(self.K):
            feat_k = feat_bundle_view[:, :, k, :] 
            pooled_k = self.bundle_pool[k](feat_k, mask) 
            bundle_feature_per_channel.append(pooled_k)
        bundle_feature = torch.stack(bundle_feature_per_channel, dim=1)  # (B, K, Dc)
        feat_retrival_view  = self.decoder.forward_all()  # (N_items, K, Dc)
        logits_per_channel = torch.einsum("bkd,nkd->bkn", bundle_feature, feat_retrival_view)
        logits = logits_per_channel.sum(dim=1)  # (B, N) 
        return logits

    @torch.no_grad()
    def vq_initialization(self):
        fused,_ = self.encoder.forward_all()
        self.quantize.vq_init(fused)

    @torch.no_grad()
    def get_indices(self):
        self.eval()
        with torch.no_grad():
            fused,_ = self.encoder.forward_all()
            quantized, ids, _ = self.quantize(fused)
        return quantized, ids
