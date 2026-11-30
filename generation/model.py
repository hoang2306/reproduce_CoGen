import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import os
from utility import TransformerEncoder
from dataset_source import artifact_path


class HierarchicalPredictionHead(nn.Module):
    def __init__(self, d_model, num_channels, num_items, depth=3):
        super().__init__()
        self.d_model = d_model
        self.num_channels = num_channels
        self.classifiers = nn.ModuleList([
            nn.Linear(d_model * 4, num_items)
            for _ in range(4)
        ])

    def forward(self, channel_feats):
        B, S,C, _ = channel_feats.shape       
        flatten_feats = channel_feats.view(B, S, -1)
        all_logits = []     
        for i in range(S):
            logits = self.classifiers[i](flatten_feats[:, i, :])
            all_logits.append(logits)
        return torch.stack(all_logits, dim = 1)

        
class PBS_Gen(nn.Module):
    def __init__(self, args, num_items, device):
        super(PBS_Gen, self).__init__()
        self.device = device
        self.d_model = args.e_dim
        self.num_slots = 4
        codebook_file = artifact_path(args, args.codebook_file)
        code_emb = torch.load(codebook_file)
        self.codebook_size = code_emb.shape[1]
        self.register_buffer('code_emb', code_emb)
        user_interest = torch.load(os.path.join(args.dataset_dir, "user_cf_feature.pt"))
        self.register_buffer('user_emb', user_interest)
        self.num_channels = 4

        self.channel_type_emb = nn.Embedding(4, self.d_model) # Shared, Img, Txt, Inter
        
        self.channel_aggregators = nn.ModuleList([
            TransformerEncoder(conf={"n_layer": 1,"dim": args.e_dim,"num_token": 200, "residual":args.residual})
            for _ in range(self.num_channels)
        ])
        self.channel_aggregators.load_state_dict(
            torch.load(artifact_path(args, args.aggerator_file))
        )
        self.user_proj = nn.Identity()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=4, 
            dim_feedforward=args.e_dim, 
            dropout=0.0,
            batch_first=True,
        )
        self.history_attn = nn.TransformerEncoder(encoder_layer, num_layers=3)

        self.slot_queries = nn.Parameter(torch.randn(1, self.num_slots, self.d_model))    
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model, nhead=4, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)

        self.output_head = HierarchicalPredictionHead(
            d_model=self.d_model,
            num_channels=self.num_channels,
            num_items=num_items,
            depth=3
        )

    def get_item_embedding_with_mask(self, item_codes: torch.Tensor,item_mask: torch.Tensor = None):
        """
        Args:
            item_codes: Tensor [B*N*I, 12] or [B*N*I, 4, 3] - padding positions should be -1
            item_mask:  Tensor [B*N*I], True means padding item

        Returns:
            item_emb: Tensor [B*NI, 4, dim] - embedding of each item & channel - padding positions are strictly zero
        """

        L= item_codes.shape[0]
        depth = 4
        item_codes = item_codes.view(L,  4, depth)
        item_codes = item_codes.clamp(min=0)

        item_emb = torch.zeros(L, 4, self.d_model,dtype=self.code_emb.dtype).to(self.device)
        for d in range(depth):
            emb_d = F.embedding(
                item_codes[..., d],
                self.code_emb[d]  
            )
            item_emb += emb_d
        if item_mask is not None:
            item_emb = item_emb.masked_fill(
                item_mask[:, None, None],
                0.0
            )

        return item_emb
    
    def get_item_embedding(self, item_codes, mask=None):
        B, N, I, _ = item_codes.shape
        x = self.get_item_embedding_with_mask(item_codes.view(B*N*I, -1), mask.view(B*N*I,)).view(B,N,I,4, -1)
        B,N,I,C,_ = x.shape
        bundle_feature_per_channel = []
        for c in range(C):
            seq_emb = x[:, :, :, c, :].view(B*N, I, self.d_model)  #[B,N,I,dim]
            pooled_k = self.channel_aggregators[c](seq_emb)    # [B*N, dim]
            bundle_feature_per_channel.append(pooled_k)
        bundle_feature = torch.stack(bundle_feature_per_channel, dim = 1)   #[B*N,c,dim]
        return bundle_feature.view(B,N,C, -1)

    def forward(self, user_id,  history_bundles, history_item_mask, bundle_mask):
        """
        user_id: (B,)
        history_bundles: (B, N_hist, 4_items, 12_codes)
        history_mask: (B,N,4)
        bundle_mask: (B,N)
        """
        B, N, _, _ = history_bundles.shape
        user_emb = self.user_proj(self.user_emb[user_id])  # (B, D)
        hist_item_embs = self.get_item_embedding(history_bundles, history_item_mask)
        channel_ids = torch.tensor([0] + [1] + [2] + [3], device=self.device)
        hist_item_embs += self.channel_type_emb(channel_ids).unsqueeze(0).unsqueeze(0)
        bundle_embs = hist_item_embs.reshape(B, 4*N, -1)
        # bundle_embs = self.bundle_agg(hist_item_embs.view(B*N,4,-1)).view(B,N,-1)
        user_emb_expanded = user_emb.unsqueeze(1)
        encoder_input = torch.cat([user_emb_expanded, bundle_embs], dim=1) # (B, 1 + N*C, D)
        user_mask_for_encoder = torch.zeros((B, 1), dtype=torch.bool, device=self.device)
        bundle_mask_expanded = bundle_mask.unsqueeze(-1).expand(B, N, self.num_channels).contiguous().view(B, N * self.num_channels) 
        encoder_input_mask = torch.cat([user_mask_for_encoder, bundle_mask_expanded], dim=1) # (B, 1 + N*C)


        momery = self.history_attn(encoder_input, src_key_padding_mask=encoder_input_mask)  # (B, 1 + N*C, D)
        slot_q = self.slot_queries.expand(B, -1, -1).unsqueeze(2)   # (B, 4, 1, D)
        channel_ids = torch.arange(self.num_channels, device=self.device)   # [0,1,2,3]
        chan_q = self.channel_type_emb(channel_ids).view(1, 1, self.num_channels, self.d_model).expand(B, -1, -1, -1)   # (B, 1, 4, D)
        full_queries = slot_q + chan_q 
        decoder_input = full_queries.flatten(1, 2)
        generated_flat = self.transformer_decoder(tgt=decoder_input, memory=momery, memory_key_padding_mask=encoder_input_mask)
        generated_features = generated_flat.view(B, self.num_slots, self.num_channels, self.d_model)
        
        logits = self.output_head(generated_features) 
                
        return logits, generated_features
        

class SetHungarianMatcher:
    def __init__(self, cost_class=1, cost_bbox=5):
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox

    @torch.no_grad()
    def forward(self, pred_logits, pred_channel_feats, tgt_codes, tgt_features):
        """
        Args:
            pred_logits:   (B, 4, 12, V) - 预测的 Code Logits
            pred_channel_features: (B, 4, 4,  D)     - 预测的 Latent Vector (Decoder 输出)
            tgt_codes:     (B, 4, 12)    - 真实的 Code ID
            tgt_features:  (B, 4, 4, D)     - 真实的 Item Embedding
        """
        B, num_pred, num_channels, _ = pred_channel_feats.shape
        _, num_tgt,_, _ = tgt_features.shape
        indices = []
        for b in range(B):
            p = pred_logits[b]
            t = tgt_codes[b]
            C = torch.zeros((p.size(0), t.size(0)), device=pred_logits.device)
            for i in range(p.size(0)):
                for j in range(t.size(0)):
                    C[i,j] = F.cross_entropy(p[i], t[j], reduction='none')

            C = C.cpu().numpy()
            src_idx, tgt_idx = linear_sum_assignment(C)
            
            indices.append((
                torch.as_tensor(src_idx, dtype=torch.int64), 
                torch.as_tensor(tgt_idx, dtype=torch.int64)
            ))
        return indices
     
class SetCriterion(nn.Module):
    def __init__(self, matcher):
        super().__init__()
        self.matcher = matcher
        self.ce_loss = nn.CrossEntropyLoss()
        
    def forward(self, pred_logits, pred_channel_feats, tgt_item_id, tgt_features, return_components=False):
        """
        pred_channel_feats: 模型生成的 Continuous Latent：[B,4,4,D]
        tgt_features:  Ground Truth 的 Item Embedding (需要 detach) [B,4,4,D]
        """
        # 1. 执行匹配 (基于 Feature 距离)
        indices = self.matcher.forward(pred_logits, pred_channel_feats, tgt_item_id, tgt_features)
        loss_ce_list = []
        loss_reg_list = []

        for b, (src_idx, tgt_idx) in enumerate(indices):
            cur_logits = pred_logits[b][src_idx]   # (4, num)
            cur_tgt_codes = tgt_item_id[b]  # (4)
            
            raw_ce_loss = F.cross_entropy(cur_logits, cur_tgt_codes, reduction='none')

            loss_ce_list.append(raw_ce_loss.mean())
            cur_pred_feat = pred_channel_feats[b][src_idx]
            cur_tgt_feat = tgt_features[b][tgt_idx]
            loss_reg = F.mse_loss(cur_pred_feat, cur_tgt_feat)
            loss_reg_list.append(loss_reg)
            
        total_loss = torch.stack(loss_ce_list).mean() 
        # Preserve the existing CE-only optimization objective. The previous
        # standalone '+ 5.0 * ...' expression did not contribute to total_loss.
        if return_components:
            return total_loss, {"cross_entropy": total_loss.detach(),
                                "feature_mse": torch.stack(loss_reg_list).mean().detach()}
        return total_loss


def inference_item_id(model, logits, beam_size=10):
    """
    [Item ID Mode] Inference
    直接基于分类 Logits 进行贪婪生成。
    
    Args:
        logits: [B, 4_slots, Num_Items] (模型直接输出的分类分数)
        beam_size: 需要生成的 Bundle 数量 (Recall@K)
    """
    model.eval()
    B, num_slots, num_items = logits.shape
    device = logits.device
    
    with torch.no_grad():
        final_recommendations = []
        
        k_fetch = beam_size * 2 + 10  
        topk_scores, topk_ids = torch.topk(logits, k=k_fetch, dim=-1)
        
        topk_scores = topk_scores.cpu()
        topk_ids = topk_ids.cpu()
        
        for b in range(B):
            user_bundles = []
            seen_global = set()
            
            slot_candidates = []
            for s in range(num_slots):
                candidates_s = []
                for k in range(k_fetch):
                    sc = topk_scores[b, s, k].item()
                    iid = topk_ids[b, s, k].item()
                    candidates_s.append((sc, iid))
                slot_candidates.append(candidates_s)
                
            slot_ptrs = [0] * num_slots
            
            for k in range(beam_size):
                current_bundle = []
                items_in_bundle = set() 
                
                for s in range(num_slots):
                    found_item = False
                    
                    while slot_ptrs[s] < len(slot_candidates[s]):
                        score, item_id = slot_candidates[s][slot_ptrs[s]]
                        slot_ptrs[s] += 1 # 指针后移
                        
                        if item_id not in seen_global and item_id not in items_in_bundle:
                            current_bundle.append(item_id)
                            items_in_bundle.add(item_id)
                            found_item = True
                            break 
                    
                    if not found_item:
                        pass
                if len(current_bundle) > 0:
                    user_bundles.append(current_bundle)
                    for item in current_bundle:
                        seen_global.add(item)
            
            final_recommendations.append(user_bundles)
            
    return final_recommendations

