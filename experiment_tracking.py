"""Shared, stage-aware W&B tracking. Credentials are read by W&B, never logged."""

import argparse
import importlib
import math
import os
from pathlib import Path
import platform
import re
import time


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def add_tracking_arguments(parser):
    group = parser.add_argument_group("Weights & Biases logging")
    group.add_argument("--wandb_mode", "--wandb-mode", choices=["offline", "online", "disabled"],
                       default=os.environ.get("WANDB_MODE", "offline"))
    group.add_argument("--wandb_project", "--wandb-project", default="CoGen")
    group.add_argument("--wandb_entity", "--wandb-entity", default=None)
    group.add_argument("--wandb_run_name", "--wandb-run-name", default=None)
    group.add_argument("--wandb_group", "--wandb-group", default=None)
    group.add_argument("--wandb_tags", "--wandb-tags", nargs="*", default=[])
    group.add_argument("--wandb_dir", "--wandb-dir", default=None,
                       help="local W&B log parent folder; defaults to the training output folder")
    group.add_argument("--wandb_log_every", "--wandb-log-every", type=positive_int, default=1,
                       help="log batch scalars every N optimizer steps (default: every step)")
    group.add_argument("--wandb_watch", "--wandb-watch", choices=["none", "gradients", "all"], default="all",
                       help="record gradient/parameter histograms, or disable them")
    group.add_argument("--wandb_watch_freq", "--wandb-watch-freq", type=positive_int, default=100)
    group.add_argument("--wandb_log_artifacts", "--wandb-log-artifacts", action="store_true",
                       help="also upload checkpoint/RQ file contents; paths and metadata are always logged")


def clean_config(value):
    """Keep secrets out of run config, including custom YAML fields."""
    if isinstance(value, dict):
        return {
            str(key): clean_config(item) for key, item in value.items()
            if not any(secret in str(key).lower() for secret in (
                "api_key", "apikey", "password", "secret", "credential", "access_token", "auth_token",
            ))
        }
    if isinstance(value, (list, tuple)):
        return [clean_config(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def optimizer_metrics(optimizer):
    """Read norms without modifying gradients or the optimizer's behavior."""
    metrics = {}
    grad_squared, param_squared = 0.0, 0.0
    for index, group in enumerate(optimizer.param_groups):
        for key in ("lr", "weight_decay", "eps"):
            if key in group:
                metrics[f"optimizer/group_{index}/{key}"] = float(group[key])
        for beta_index, beta in enumerate(group.get("betas", ())):
            metrics[f"optimizer/group_{index}/beta{beta_index + 1}"] = float(beta)
        # Per-tensor reductions avoid concatenating large embedding tables.
        for parameter in group["params"]:
            param_squared += parameter.detach().float().norm().item() ** 2
            if parameter.grad is not None:
                gradient = parameter.grad.detach()
                if gradient.is_sparse:
                    gradient = gradient.coalesce().values()
                grad_squared += gradient.float().norm().item() ** 2
    metrics["optimizer/grad_norm"] = math.sqrt(grad_squared)
    metrics["optimizer/parameter_norm"] = math.sqrt(param_squared)
    return metrics


def cuda_metrics(device):
    if str(device).startswith("cuda"):
        torch = importlib.import_module("torch")
        return {f"gpu/{name}_mb": getattr(torch.cuda, name)(device) / (1024 ** 2)
                for name in ("memory_allocated", "memory_reserved", "max_memory_allocated")}
    return {}


class ExperimentTracker:
    def __init__(self, args=None, pipeline="completion", output_dir="."):
        self.args = args
        self.pipeline = pipeline
        self.output_dir = output_dir
        self.run = None
        self.sdk = None
        self.global_step = 0
        self.stage_step = 0
        self.stage = "initializing"
        self.phase = "initializing"
        self.watched_model = None
        self.started_at = time.perf_counter()

    @property
    def enabled(self):
        return self.run is not None

    def __enter__(self):
        mode = getattr(self.args, "wandb_mode", "disabled")
        if mode == "disabled":
            return self
        try:
            self.sdk = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError("Install W&B with: pip install wandb (or use --wandb_mode disabled)") from exc
        log_dir = Path(self.args.wandb_dir or self.output_dir).expanduser().resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        plan = getattr(self.args, "stage", self.pipeline)
        self.run = self.sdk.init(
            project=self.args.wandb_project, entity=self.args.wandb_entity,
            name=self.args.wandb_run_name or f"{self.args.name}-{self.pipeline}-{plan}",
            group=self.args.wandb_group, job_type=f"{self.pipeline}-{plan}",
            tags=[self.args.name, self.pipeline, plan, *self.args.wandb_tags],
            config=clean_config(vars(self.args)), mode=mode, dir=str(log_dir),
        )
        self.run.define_metric("global_step")
        self.run.define_metric("*", step_metric="global_step")
        self.run.summary.update({"status": "running", "pipeline": self.pipeline, "stage": self.stage})
        self.config({"runtime": {"python": platform.python_version(), "platform": platform.platform()}})
        print(f"[W&B] mode={mode}, local logs={log_dir}, run={self.run.name}")
        return self

    def __exit__(self, error_type, error, traceback):
        if self.enabled:
            status = "finished" if error_type is None else (
                "interrupted" if issubclass(error_type, KeyboardInterrupt) else "failed"
            )
            self.run.summary.update({"status": status, "global_step": self.global_step,
                                     "runtime/total_seconds": time.perf_counter() - self.started_at})
            if error_type is not None:
                self.run.summary["error_type"] = error_type.__name__
            self.run.finish(exit_code=0 if error_type is None else 1)
        return False

    def config(self, values):
        if self.enabled:
            self.run.config.update(clean_config(values), allow_val_change=True)

    def summary(self, values):
        if self.enabled:
            self.run.summary.update({f"{self.stage}/{key}": value for key, value in values.items()})

    def log(self, metrics, epoch=None, phase=None):
        if not self.enabled:
            return
        if phase is not None:
            self.phase = phase
        values = {f"{self.stage}/{key}": value for key, value in metrics.items()}
        values.update(global_step=self.global_step, stage=self.stage, phase=self.phase,
                      stage_id={"base": 1, "rq": 2, "generation": 3}.get(self.stage, 0))
        values[f"{self.stage}/step"] = self.stage_step
        if epoch is not None:
            values[f"{self.stage}/epoch"] = epoch
        self.run.log(values)
        self.run.summary.update({"stage": self.stage, "phase": self.phase})

    def set_stage(self, stage, model=None, phase="train"):
        self.stage, self.phase, self.stage_step = stage, phase, 0
        self.log({"stage_started": 1})
        if model is not None:
            self.model_info(model)

    def model_info(self, model):
        if not self.enabled:
            return
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        self.summary({"model/parameters": total, "model/trainable_parameters": trainable,
                      "model/frozen_parameters": total - trainable})
        if self.args.wandb_watch != "none":
            if self.watched_model is not None:
                self.run.unwatch(self.watched_model)
            self.run.watch(model, log=self.args.wandb_watch, log_freq=self.args.wandb_watch_freq, log_graph=False)
            self.watched_model = model

    def should_log_batch(self):
        return self.enabled and (self.stage_step + 1) % self.args.wandb_log_every == 0

    def optimizer_info(self, optimizer):
        self.config({f"{self.stage}/optimizer": {
            "type": type(optimizer).__name__,
            "groups": [{key: value for key, value in group.items() if key != "params"}
                       for group in optimizer.param_groups],
        }})

    def batch_diagnostics(self, optimizer, device):
        # Call after backward and BEFORE optimizer.step, for the current gradients.
        return {**optimizer_metrics(optimizer), **cuda_metrics(device)} if self.should_log_batch() else {}

    def log_batch(self, losses, diagnostics, epoch, batch, batch_size, seconds):
        emit = self.should_log_batch()
        self.global_step += 1
        self.stage_step += 1
        if emit:
            self.log({**{f"train/batch/{key}": value for key, value in losses.items()}, **diagnostics,
                      "train/batch/index": batch, "train/batch/samples": batch_size,
                      "train/batch/seconds": seconds,
                      "train/batch/samples_per_second": batch_size / max(seconds, 1e-9)}, epoch=epoch)

    def record_files(self, name, paths, kind="model", metadata=None):
        if not self.enabled:
            return
        paths = [Path(path).resolve() for path in paths]
        details = {"files": [{"path": str(path), "bytes": path.stat().st_size} for path in paths],
                   "global_step": self.global_step, "stage": self.stage, **(metadata or {})}
        self.summary({f"files/{name}": details})
        self.log({f"files/{name}/saved": 1})
        if self.args.wandb_log_artifacts:
            artifact_name = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"{self.run.id}-{self.stage}-{name}")
            artifact = self.sdk.Artifact(artifact_name, type=kind, metadata=details)
            for path in paths:
                artifact.add_file(str(path))
            self.run.log_artifact(artifact, aliases=["latest", self.stage])
