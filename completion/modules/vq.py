import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from numbers import Integral
from .utility import L2NormalizationLayer
from .kmeans import kmeans_init_, nearest_centroid_indices, validate_chunk_size

class VectorQuantizer(nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25,
                 distance_chunk_size: int = 1024):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.distance_chunk_size = validate_chunk_size(distance_chunk_size)
        sim_vq = False  # Placeholder, set as needed
        codebook_normalize = False  # Placeholder, set as needed
        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim, bias=False) if sim_vq else nn.Identity(),
            L2NormalizationLayer(dim=-1) if codebook_normalize else nn.Identity()
        )
        if sim_vq:
            nn.init.orthogonal_(self.out_proj[0].weight)

    @torch.no_grad()
    def _kmeans_init(self, x) -> None:
        kmeans_init_(self.embeddings.weight, x=x[:], chunk_size=self.distance_chunk_size)

    def forward(self, z_e, mask: Optional[torch.Tensor] = None):
        # z_e: (N, D)
        N, D = z_e.shape
        if mask is None:
            mask = torch.zeros(N, dtype=torch.bool, device=z_e.device)
        mask = mask.view(N)
        n_valid = (~mask).sum().item()
        z_e_valid = z_e[~mask]  # (B_valid, D)
        eW = self.out_proj(self.embeddings.weight)
        encoding_indices_valid = nearest_centroid_indices(z_e_valid, eW, self.distance_chunk_size)
        z_qw = eW[encoding_indices_valid]  # (B_valid, D)
        e_latent_loss = F.mse_loss(z_qw.detach(), z_e_valid)
        q_latent_loss = F.mse_loss(z_qw, z_e_valid.detach())
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        z_q_st = z_e_valid + (z_qw - z_e_valid).detach()


        z_out = torch.zeros_like(z_e)
        z_out[~mask] = z_q_st
        z_out[mask] = 0     # [B, D]

        encoding_indices = torch.full((N,), -1, device=z_e.device, dtype=torch.long)
        encoding_indices[~mask] = encoding_indices_valid

        return z_out, vq_loss, encoding_indices


class ResidualVectorQuantizer(nn.Module):

    def __init__(self, num_e, num_quantizers, e_dim, distance_chunk_size=1024):
        super().__init__()
        self.num_e = num_e
        self.e_dim = e_dim
        self.num_quantizers = num_quantizers
        self.vq_layers = nn.ModuleList([VectorQuantizer(num_e, e_dim, distance_chunk_size=distance_chunk_size)
                                        for i in range(self.num_quantizers) ])
        self.dropout_prob = 0.0
    
    def vq_ini(self, x):    # x:[len_data, e_dim]
        x_q = 0
        residual = x
        for idx, quantizer in enumerate(self.vq_layers):

            quantizer._kmeans_init(residual)    # x_res: [len_data, e_dim]
            z_q, _, _ = quantizer(residual)
            residual = residual - z_q


    def forward(self, x, mask):
        all_losses = []
        all_indices = []

        x_q = 0
        residual = x

        for idx, quantizer in enumerate(self.vq_layers):
            
            x_res, loss, indices = quantizer(residual,mask)
            residual = residual - x_res
            x_q = x_q + x_res

            all_losses.append(loss)
            all_indices.append(indices)

        mean_losses = torch.stack(all_losses).mean()
        all_indices = torch.stack(all_indices, dim=-1)

        return x_q,  mean_losses, all_indices
    

class Quantize__share(nn.Module):
    def __init__(
        self,
        n_embed,
        num_quantizers,
        embed_dim,
        commitment_weight: float = 0.25,
        distance_chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        # n_embed describes the feature channels, not the residual layers.
        # All channels use the same RQ stack, whose embeddings need one size.
        if not isinstance(n_embed, (list, tuple)) or not n_embed:
            raise ValueError("n_embed must be a non-empty list of codebook sizes, one per feature channel")
        if any(isinstance(size, bool) or not isinstance(size, Integral) or size <= 0 for size in n_embed):
            raise ValueError("Each codebook size in n_embed must be a positive integer")
        if len(set(n_embed)) != 1:
            raise ValueError("Shared RQ requires the same codebook size for every feature channel")
        for name, value in (("num_quantizers", num_quantizers), ("embed_dim", embed_dim)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.K = len(n_embed)
        self.codebook_size = int(n_embed[0])
        self.distance_chunk_size = validate_chunk_size(distance_chunk_size)
        self.rqs = ResidualVectorQuantizer(
                num_e=self.codebook_size,
                num_quantizers=int(num_quantizers),
                e_dim=int(embed_dim),
                distance_chunk_size=self.distance_chunk_size,
            )


    @torch.no_grad()
    def vq_init(self,x):
        self.eval()
        x = x[:3000,:,:]
        N,K,_ = x.shape
        self.rqs.vq_ini(x.view(N*K,-1))
        self.train()

    def forward(self, z_e: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # print(z_e.shape)
        N, K, D = z_e.shape
        total_loss = torch.tensor(0.0, device=z_e.device)        
        quantize_loss = torch.tensor(0.0, device = z_e.device)
        reconstructed_embs = [] 
        embs, sem_ids = [], []
        if mask is not None:
            mask = mask.view(N)
            valid_mask = ~mask
        else:
            valid_mask = torch.ones(N, dtype=torch.bool, device=z_e.device)

        for i in range(K):
            z_in = z_e[:,i,:]
            q_out, vq_loss, id = self.rqs(z_in, mask)
            quantize_loss += vq_loss
            embs.append(q_out)
            sem_ids.append(id)
            if valid_mask.any():
                rec_loss = F.mse_loss(z_in[valid_mask], q_out[valid_mask])
            else:
                rec_loss = torch.tensor(0.0, device=z_e.device)
            total_loss += vq_loss+ rec_loss 

        embs = torch.stack(embs, dim=1)
        sem_ids = torch.stack(sem_ids, dim=1)

        return embs, sem_ids, total_loss
