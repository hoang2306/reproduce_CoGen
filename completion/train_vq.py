import logging
import json
import numpy as np
import torch
from torch import optim
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
import os
import time
import math
from datetime import datetime
from modules.utility import add_unique_index, TransformerEncoder
from modules.vq import Quantize__share
from experiment_tracking import ExperimentTracker


class Trainer(object):
    def __init__(self, args, model, device, tracker=None):
        self.loss_path = "train_loss.json"
        self.metric_path = "metric.txt"
        self.log_path  = "log.txt"
        self.args = args
        self.tracker = tracker if tracker is not None else ExperimentTracker()
        self.device = device
        self.model = model.to(self.device)
        self.lr = args.lr
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.weight_decay = args.weight_decay
        self.val_epoch = args.val_epoch
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.K = len(args.num_emb_list)
        self.best_val_recall_10 = 0.0
        self.best_val_ndcg_10 = 0.0
        self.best_epoch = None
        self.start_epoch = 0
        self.best_recall_ckpt = "best_recall_model.pth"
        self.output_dir = getattr(self.args, "output_dir", self.args.name)
        os.makedirs(self.output_dir, exist_ok=True)
        self._init_optimizer()

    def _enter_vq_stage(self):
        # Load best Stage 1 checkpoint (base model without RQ)
        self._load_checkpoint("best_recall_model.pth", required=True,
                              checkpoint_path=getattr(self.args, "base_checkpoint", None))

        # Reinitialize RQ and bundle pool for Stage 2.
        self.model.quantize = Quantize__share(
            self.args.num_emb_list, self.args.rq_depth, self.args.e_dim,
            distance_chunk_size=getattr(self.args, "rq_chunk_size", 1024),
        ).to(self.device)
        self.model.bundle_pool = nn.ModuleList([
            TransformerEncoder(conf={
                "n_layer": 1,
                "dim": self.args.e_dim,
                "num_token": self.args.num_token,
                "device": self.device,
                "residual": self.args.residual
            }) for _ in range(self.K)
        ]).to(self.device)

        # Freeze base model, only train RQ + bundle pool
        for _, p in self.model.named_parameters():
            p.requires_grad = False
        for _, p in self.model.quantize.named_parameters():
            p.requires_grad = True
        for _, p in self.model.bundle_pool.named_parameters():
            p.requires_grad = True

        self._initialize_codebook()
        self.best_recall_ckpt = "best_recall_model_rq.pth"
        self.start_epoch = 0
        self.best_val_recall_10 = 0.0
        self.best_val_ndcg_10 = 0.0
        self.best_epoch = None
        self._init_optimizer()

    def save_codes(self):
        self.model.eval()
        codebook_list = []
        with torch.no_grad():
            for i, vq_layer in enumerate(self.model.quantize.rqs.vq_layers):
                weight = vq_layer.embeddings.weight.detach().cpu()
                codebook_list.append(weight)

        final_codebooks = torch.stack(codebook_list, dim=0) 
        print(final_codebooks.shape)
        torch.save(final_codebooks, os.path.join(self.output_dir, "codebooks.pt"))
        _,item_ids_raw = self.model.get_indices()
        item_ids = item_ids_raw.detach().cpu().long()
        torch.save(item_ids, os.path.join(self.output_dir, "item_ids.pt"))
        bundle_pool_state = self.model.bundle_pool.state_dict()
        torch.save(bundle_pool_state, os.path.join(self.output_dir, "bundle_pool.pt"))
        self.tracker.record_files("rq-codes", [os.path.join(self.output_dir, filename) for filename in
                                  ("codebooks.pt", "item_ids.pt", "bundle_pool.pt")], kind="rq-codes",
                                  metadata={"codebooks_shape": list(final_codebooks.shape),
                                            "item_ids_shape": list(item_ids.shape)})

    def _init_optimizer(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(
            trainable_params, 
            lr=self.lr, 
            weight_decay=self.weight_decay
        )
        self.model.train()
        self.tracker.optimizer_info(self.optimizer)
        print(f"✅ Optimizer initialized with {len(trainable_params)} trainable parameters.")

    def _load_checkpoint(self, filename="best_recall_model.pth", required=False, checkpoint_path=None):
        ckpt_path = (os.path.abspath(os.path.expanduser(checkpoint_path)) if checkpoint_path is not None
                     else os.path.join(self.output_dir, filename))
        if os.path.isfile(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            if checkpoint.get("selection_split") != "val":
                raise ValueError(
                    f"Checkpoint {ckpt_path} was not marked as validation-selected. "
                    "Retrain --stage base with this branch; older test-selected checkpoints cannot be reused."
                )
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            self.tracker.summary({"checkpoint/loaded_path": os.path.abspath(ckpt_path),
                                  "checkpoint/loaded_epoch": checkpoint["epoch"] + 1})
            print(f"✅ Loaded checkpoint from {ckpt_path} (epoch {checkpoint['epoch']})")
        else:
            message = f"No checkpoint found at {ckpt_path}."
            if required:
                raise FileNotFoundError(message + " Check --base_checkpoint, or run --stage base before --stage rq.")
            print(f"⚠️ {message} Start training from scratch.")

    def _save_checkpoint(self, epoch, filename=None):
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_recall_10": self.best_val_recall_10,
            "best_val_ndcg_10": self.best_val_ndcg_10,
            "selection_split": "val",
            "selection_metric": "val/recall@10 (tie: val/ndcg@10)",
            "stage": self.tracker.stage,
        }
        # 如果没传文件名，则按 epoch 命名，否则按指定名称（如 best_recall_model.pth）保存
        save_name = f"{epoch}.pth" if filename is None else filename
        save_path = os.path.join(self.output_dir, save_name)
        torch.save(ckpt, save_path)
        self.tracker.summary({"best/epoch": epoch + 1})
        self.tracker.record_files(save_name, [save_path], metadata={"epoch": epoch + 1,
                                  "selection_split": "val",
                                  "best_val_recall@10": self.best_val_recall_10,
                                  "best_val_ndcg@10": self.best_val_ndcg_10})
        print(f"💾 Checkpoint saved: {save_path}")

    def _train_epoch(self, data_loader, use_vq=False, vq_only=False, epoch=1):
        self.model.train()
        total_loss = 0
        vq_loss_sum = 0
        b_loss_sum = 0
        cl_b_loss_sum = 0
        optimized_loss_sum = 0
        num_batches = 0
        pbar = tqdm(data_loader, desc=f"{self.tracker.stage}: {self.tracker.phase}", leave=False)
        for batch_index, batch in enumerate(pbar, start=1):
            batch_started = time.perf_counter()
            batch = [x.to(self.device) for x in batch]
            self.optimizer.zero_grad()
            loss, b_loss, cl_b_loss, vq_loss = self.model(batch, use_vq)
            train_loss = vq_loss if vq_only else loss
            train_loss.backward()
            diagnostics = self.tracker.batch_diagnostics(self.optimizer, self.device)
            self.optimizer.step()
            total_loss += loss.item()
            vq_loss_sum += vq_loss.item()
            b_loss_sum += b_loss.item()
            cl_b_loss_sum += cl_b_loss.item()
            num_batches += 1
            optimized_loss_sum += train_loss.item()
            self.tracker.log_batch(
                {"total_loss": loss.item(), "optimization_loss": train_loss.item(),
                 "vq_loss": vq_loss.item(), "b_loss": b_loss.item(), "cl_b_loss": cl_b_loss.item()},
                diagnostics, epoch, batch_index, int(batch[0].shape[0]), time.perf_counter() - batch_started,
            )

            pbar.set_postfix({
                "L_total": f"{loss.item():.4f}",
                "L_vq": f"{vq_loss.item():.4f}",
                "L_b": f"{b_loss.item():.4f}",
                "L_cl_b": f"{cl_b_loss.item():.4f}",
            })
        print("train loss:",total_loss / num_batches)

        avg_losses = {
            "total_loss": total_loss / num_batches,
            "optimization_loss": optimized_loss_sum / num_batches,
            "vq_loss": vq_loss_sum / num_batches,
            "b_loss": b_loss_sum / num_batches,
            "cl_b_loss": cl_b_loss_sum / num_batches,
        }
        return avg_losses

    @torch.no_grad()
    def _val_epoch(self):
        self.model.eval()
        codes_seen = set()
        total = 0
        _, indices = self.model.get_indices()
        indices = indices.cpu().numpy()
        for row in indices:
            code = "-".join(map(str, row.astype(int)))
            codes_seen.add(code)
            total += 1
        print(total)
        collision_rate = 1.0 - len(codes_seen) / total if total > 0 else 0.0
        return collision_rate

    @torch.no_grad()
    def _initialize_codebook(self):
        print("Initializing VQ codebook...")
        self.model.eval()
        self.model.vq_initialization()

    def train(self, dataset, run_stage1=True, run_stage2=False, stage1_epochs=None, stage2_epochs=None):
        if self.val_epoch < 1:
            raise ValueError("val_epoch must be at least 1")
        if run_stage1:
            self.tracker.set_stage("base", self.model)
            use_vq = False  
            train_log = []
            n_epochs = self.epochs if stage1_epochs is None else stage1_epochs
            if n_epochs < 1:
                raise ValueError("Base training requires at least one epoch")
            self.best_val_recall_10, self.best_val_ndcg_10, self.best_epoch = 0.0, 0.0, None
            self.best_recall_ckpt = "best_recall_model.pth"
            self._init_optimizer()  # ensure optimizer matches current trainable params

            for epoch in range(0, n_epochs):
                epoch_started = time.perf_counter()
                self.tracker.phase = "train"
                print(f"[Stage1] Epoch {epoch} / {n_epochs}")
                train_loss = self._train_epoch(dataset.train_loader, use_vq, epoch=epoch + 1)

                avg_losses = {k: (v.item() if torch.is_tensor(v) else float(v)) for k, v in train_loss.items()}
                train_log.append({"epoch": epoch, **avg_losses})
                self.tracker.log({f"train/epoch/{key}": value for key, value in avg_losses.items()}, epoch=epoch + 1)

                if (epoch + 1) % self.val_epoch == 0 or epoch + 1 == n_epochs:
                    with open(os.path.join(self.output_dir, self.loss_path), "w") as f:
                        json.dump(train_log, f, indent=2)

                    metrics = {}
                    evaluation_started = time.perf_counter()
                    metrics["val"] = self.test(dataset.val_loader, use_vq)
                    self._select_checkpoint(metrics["val"], epoch)
                    # Monitoring only: checkpoint selection above uses val alone.
                    metrics["test"] = self.test(dataset.test_loader, use_vq)

                    for topk in [5, 10, 20, 40, 80]:
                        write_log(os.path.join(self.output_dir, self.metric_path), topk, metrics)
                    self._log_evaluation(metrics, epoch + 1, evaluation_started)
                self.tracker.log({"time/epoch_seconds": time.perf_counter() - epoch_started}, epoch=epoch + 1, phase="train")
            self._report_final_test(dataset.test_loader, use_vq=False)
            self.tracker.summary({"status": "finished", "epochs_completed": n_epochs})
        if run_stage2:
            self.tracker.set_stage("rq", phase="codebook_init")
            initialization_started = time.perf_counter()
            self._enter_vq_stage()
            self.tracker.model_info(self.model)
            self.tracker.log({"time/codebook_init_seconds": time.perf_counter() - initialization_started})
            use_vq = True

            train_log = []
            n_epochs = self.epochs if stage2_epochs is None else stage2_epochs
            if n_epochs < 1:
                raise ValueError("RQ training requires at least one epoch")

            vq_warmup_epochs = self.args.vq_warmup_epochs
            for epoch in range(0, n_epochs):
                epoch_started = time.perf_counter()
                vq_only = (epoch < vq_warmup_epochs)
                self.tracker.phase = "warmup" if vq_only else "finetune"
                stage_tag = "VQ-warmup" if vq_only else "VQ"
                print(f"[Stage2-{stage_tag}] Epoch {epoch} / {n_epochs}")
                train_loss = self._train_epoch(dataset.train_loader, use_vq, vq_only=vq_only, epoch=epoch + 1)

                avg_losses = {k: (v.item() if torch.is_tensor(v) else float(v)) for k, v in train_loss.items()}
                train_log.append({"epoch": epoch, **avg_losses})
                self.tracker.log({**{f"train/epoch/{key}": value for key, value in avg_losses.items()},
                                  "warmup": int(vq_only)}, epoch=epoch + 1)

                if (epoch + 1) % self.val_epoch == 0 or epoch + 1 == n_epochs:
                    with open(os.path.join(self.output_dir, self.loss_path), "w") as f:
                        json.dump(train_log, f, indent=2)

                    metrics = {}
                    evaluation_started = time.perf_counter()
                    metrics["val"] = self.test(dataset.val_loader, use_vq)
                    self._select_checkpoint(metrics["val"], epoch)
                    # Monitoring only: checkpoint selection above uses val alone.
                    metrics["test"] = self.test(dataset.test_loader, use_vq)

                    for topk in [5, 10, 20, 40, 80]:
                        write_log(os.path.join(self.output_dir, self.metric_path), topk, metrics)
                    self._log_evaluation(metrics, epoch + 1, evaluation_started)
                    if self.tracker.enabled:
                        collision_started = time.perf_counter()
                        collision_rate = self._val_epoch()
                        self.tracker.log({"val/code_collision_rate": collision_rate,
                                          "time/code_collision_seconds": time.perf_counter() - collision_started}, epoch=epoch + 1)
                self.tracker.log({"time/epoch_seconds": time.perf_counter() - epoch_started}, epoch=epoch + 1)
            # Both final test and code export use the validation-selected weights.
            self._report_final_test(dataset.test_loader, use_vq=True)
            self.save_codes()
            self.tracker.summary({"status": "finished", "epochs_completed": n_epochs})
        return self.best_val_recall_10, self.best_val_ndcg_10

    def _select_checkpoint(self, validation_metrics, epoch):
        recall = float(validation_metrics["recall"][10])
        ndcg = float(validation_metrics["ndcg"][10])
        if not (math.isfinite(recall) and math.isfinite(ndcg)):
            raise ValueError("Validation Recall@10 and NDCG@10 must be finite")
        if self.best_epoch is None or (recall, ndcg) > (self.best_val_recall_10, self.best_val_ndcg_10):
            self.best_val_recall_10, self.best_val_ndcg_10 = recall, ndcg
            self.best_epoch = epoch + 1
            print(f"[{self.tracker.stage}] New best validation Recall@10={recall:.4f}, NDCG@10={ndcg:.4f}")
            self._save_checkpoint(epoch, filename=self.best_recall_ckpt)

    def _report_final_test(self, test_loader, use_vq):
        if self.best_epoch is None:
            raise RuntimeError("No validation-selected checkpoint was saved in this stage")
        self._load_checkpoint(self.best_recall_ckpt, required=True)
        print(f"[{self.tracker.stage}] Final test on best validation checkpoint (epoch {self.best_epoch})")
        started = time.perf_counter()
        metrics = self.test(test_loader, use_vq)
        values = {f"test/{metric}@{topk}": float(value)
                  for metric, topks in metrics.items() for topk, value in topks.items()}
        self.tracker.log({**values, "time/final_test_seconds": time.perf_counter() - started},
                         epoch=self.best_epoch, phase="final_test")
        self.tracker.summary({f"final/{key}": value for key, value in values.items()})
        for topk in [5, 10, 20, 40, 80]:
            write_log(os.path.join(self.output_dir, self.metric_path), topk, {"test": metrics})

    def _log_evaluation(self, metrics, epoch, started_at):
        values = {f"{split}/{metric}@{topk}": float(value)
                  for split, scores in metrics.items() for metric, topks in scores.items()
                  for topk, value in topks.items()}
        values["time/evaluation_seconds"] = time.perf_counter() - started_at
        self.tracker.log(values, epoch=epoch)
        self.tracker.summary({"best/val/recall@10": self.best_val_recall_10,
                              "best/val/ndcg@10": self.best_val_ndcg_10,
                              "checkpoint/selection_metric": "val/recall@10 (tie: val/ndcg@10)"})

    def test(self, dataloader, user_vq = False):
        tmp_metrics = {}
        for m in ["recall", "ndcg"]:
            tmp_metrics[m] = {}
            for topk in [5, 10, 20, 40, 80]:
                tmp_metrics[m][topk] = [0, 0]

        self.model.eval()
        pbar = tqdm(dataloader, total=len(dataloader))
        for index, b_i_input, seq_b_i_input, b_i_gt in pbar:
            pred_i = self.model.evaluate(
                None, (index.to(self.device), b_i_input.to(self.device), seq_b_i_input.to(self.device)), user_vq)
            pred_i = pred_i - 1e8 * b_i_input.to(self.device)  # mask
            tmp_metrics = get_metrics(
                tmp_metrics, b_i_gt.to(self.device), pred_i, [5, 10, 20, 40, 80])
        
        metrics = {}
        for m, topk_res in tmp_metrics.items():
            metrics[m] = {}
            for topk, res in topk_res.items():
                metrics[m][topk] = res[0] / res[1]

        return metrics

def get_metrics(metrics, grd, pred, topks):
    tmp = {"recall": {}, "ndcg": {}}
    for topk in topks:
        _, col_indice = torch.topk(pred, topk)
        row_indice = torch.zeros_like(col_indice) + torch.arange(
            pred.shape[0], device=pred.device, dtype=torch.long).view(-1, 1)
        is_hit = grd[row_indice.view(-1), col_indice.view(-1)].view(-1, topk)

        tmp["recall"][topk] = get_recall(pred, grd, is_hit, topk)
        tmp["ndcg"][topk] = get_ndcg(pred, grd, is_hit, topk)

    for m, topk_res in tmp.items():
        for topk, res in topk_res.items():
            for i, x in enumerate(res):
                metrics[m][topk][i] += x

    return metrics

def get_recall(pred, grd, is_hit, topk):
    epsilon = 1e-8
    hit_cnt = is_hit.sum(dim=1)
    num_pos = grd.sum(dim=1)

    denorm = pred.shape[0] - (num_pos == 0).sum().item()
    nomina = (hit_cnt/(num_pos+epsilon)).sum().item()

    return [nomina, denorm]

def get_ndcg(pred, grd, is_hit, topk):
    def DCG(hit, topk, device):
        hit = hit/torch.log2(torch.arange(2, topk+2,
                             device=device, dtype=torch.float))
        return hit.sum(-1)

    def IDCG(num_pos, topk, device):
        hit = torch.zeros(topk, dtype=torch.float).to(device)
        hit[:num_pos] = 1
        return DCG(hit, topk, device)

    device = grd.device
    IDCGs = torch.empty(1+topk, dtype=torch.float).to(device)
    IDCGs[0] = 1 
    for i in range(1, topk+1):
        IDCGs[i] = IDCG(i, topk, device)

    num_pos = grd.sum(dim=1).clamp(0, topk).to(torch.long)
    dcg = DCG(is_hit, topk, device)

    idcg = IDCGs[num_pos]
    ndcg = dcg/idcg.to(device)

    denorm = pred.shape[0] - (num_pos == 0).sum().item()
    nomina = ndcg.sum().item()

    return [nomina, denorm]

def log_metrics(model, metrics, run, log_path, epoch, batch_anchor, best_metrics, best_perform, best_epoch):
    for topk in [5,10,20,40,80]:
        write_log(run, log_path, topk, batch_anchor, metrics)

    log = open(log_path, "a")

    topk_ = 20
    print("top%d as the final evaluation standard" % (topk_))
    is_better = False
    if metrics["val"]["recall"][topk_] > best_metrics["val"]["recall"][topk_] and metrics["val"]["ndcg"][topk_] > best_metrics["val"]["ndcg"][topk_]:
        is_better = True
        best_epoch = epoch
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for topk in [5,10,20,40,80]:
            for key, res in best_metrics.items():
                for metric in res:
                    best_metrics[key][metric][topk] = metrics[key][metric][topk]

            best_perform["test"][topk] = "%s, Best in epoch %d, TOP %d: REC_T=%.5f, NDCG_T=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["test"]["recall"][topk], best_metrics["test"]["ndcg"][topk])
            best_perform["val"][topk] = "%s, Best in epoch %d, TOP %d: REC_V=%.5f, NDCG_V=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["val"]["recall"][topk], best_metrics["val"]["ndcg"][topk])
            print(best_perform["val"][topk])
            print(best_perform["test"][topk])
            log.write(best_perform["val"][topk] + "\n")
            log.write(best_perform["test"][topk] + "\n")

    log.close()

    return best_metrics, best_perform, best_epoch, is_better

def write_log(log_path,topk, metrics):
    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a") as log:
        for split, scores in metrics.items():
            line = "%s, Top_%d, %s: recall: %f, ndcg: %f" % (
                curr_time, topk, split.capitalize(), scores["recall"][topk], scores["ndcg"][topk])
            log.write(line + "\n")
            print(line)
