"""Test tracking and real training-loop instrumentation without torch or a W&B account."""

import argparse
import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import experiment_tracking as tracking


ROOT = Path(__file__).resolve().parents[1]


class FakeConfig(dict):
    def update(self, values, **kwargs):
        super().update(values)


class FakeRun:
    def __init__(self):
        self.id, self.name = "test-id", "test-run"
        self.config, self.summary, self.history = FakeConfig(), {}, []
        self.define_metric, self.finish = Mock(), Mock()
        self.watch, self.unwatch, self.log_artifact = Mock(), Mock(), Mock()

    def log(self, values):
        self.history.append(values)


class Scalar:
    def __init__(self, value):
        self.value = float(value)
        self.grad = None
        self.requires_grad = True
        self.is_sparse = False

    def item(self):
        return self.value

    def __float__(self):
        return self.value

    def detach(self):
        return self

    def float(self):
        return self

    def norm(self):
        return Scalar(abs(self.value))

    def numel(self):
        return 1

    def backward(self):
        pass


class FakeModel:
    def __init__(self):
        self.weights = [Scalar(3), Scalar(4)]

    def parameters(self):
        return iter(self.weights)

    def train(self):
        pass

    def __call__(self, batch, use_vq):
        for parameter in self.weights:
            parameter.grad = Scalar(2)
        return tuple(Scalar(value) for value in (10, 7, 1, 2 if use_vq else 0))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = FakeRun()
        self.sdk = SimpleNamespace(init=Mock(return_value=self.run), Artifact=Mock())
        self.import_patch = patch.object(tracking.importlib, "import_module", return_value=self.sdk)

    def args(self, extra=()):
        parser = argparse.ArgumentParser()
        tracking.add_tracking_arguments(parser)
        args = parser.parse_args(["--wandb_mode", "offline", "--wandb_dir", str(self.root), *extra])
        args.name, args.stage = "ifashion", "all"
        return args

    @contextlib.contextmanager
    def tracker(self, extra=()):
        with self.import_patch, contextlib.redirect_stdout(io.StringIO()):
            with tracking.ExperimentTracker(self.args(extra), "completion", self.root) as tracker:
                yield tracker

    def test_default_offline_and_disabled_without_dependency(self):
        with patch.dict(os.environ, {"WANDB_MODE": "offline"}):
            parser = argparse.ArgumentParser()
            tracking.add_tracking_arguments(parser)
            self.assertEqual(parser.parse_args([]).wandb_mode, "offline")
        with patch.object(tracking.importlib, "import_module", side_effect=AssertionError("must not import")):
            with tracking.ExperimentTracker(self.args(["--wandb_mode", "disabled"])) as tracker:
                self.assertFalse(tracker.enabled)
                tracker.set_stage("base", FakeModel())
                tracker.log_batch({}, {}, 1, 1, 2, 1)
                self.assertEqual(tracker.global_step, 1)

    def test_missing_sdk_actionable_error(self):
        with patch.object(tracking.importlib, "import_module", side_effect=ImportError):
            with self.assertRaisesRegex(RuntimeError, "pip install wandb"):
                with tracking.ExperimentTracker(self.args()):
                    pass

    def test_config_redaction_and_no_environment_dump(self):
        args = self.args()
        args.wandb_api_key = "do-not-record"
        args.custom = {"password": "hidden", "nested": {"access_token": "hidden", "batch_size": 12}}
        args.num_token = 200
        with self.import_patch, contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, {"WANDB_API_KEY": "env-hidden"}):
            with tracking.ExperimentTracker(args, output_dir=self.root) as tracker:
                tracker.config({"runtime/device": "cpu"})
        config = self.sdk.init.call_args.kwargs["config"]
        self.assertNotIn("wandb_api_key", config)
        self.assertNotIn("password", config["custom"])
        self.assertEqual(config["custom"]["nested"], {"batch_size": 12})
        self.assertEqual(config["num_token"], 200)
        self.assertNotIn("env-hidden", json.dumps(config))
        self.assertEqual(self.sdk.init.call_args.kwargs["mode"], "offline")

    def test_monotonic_steps_stage_reset_and_epoch_metrics(self):
        with self.tracker() as tracker:
            for stage in ("base", "rq", "generation"):
                tracker.set_stage(stage)
                tracker.log_batch({"total_loss": 1.5}, {}, 1, 1, 8, 2)
                tracker.log({"test/recall@10": 0.75}, epoch=1)
        steps = [row["global_step"] for row in self.run.history]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(tracker.global_step, 3)
        for stage in ("base", "rq", "generation"):
            rows = [row for row in self.run.history if f"{stage}/train/batch/total_loss" in row]
            self.assertEqual(rows[0][f"{stage}/step"], 1)
            self.assertEqual(rows[0][f"{stage}/epoch"], 1)
            self.assertEqual(rows[0][f"{stage}/train/batch/samples_per_second"], 4)
        self.run.define_metric.assert_any_call("*", step_metric="global_step")
        self.assertEqual(self.run.summary["status"], "finished")
        self.run.finish.assert_called_once_with(exit_code=0)

    def test_sampling_diagnostics_and_model_watch_after_freezing(self):
        model = FakeModel()
        optimizer = SimpleNamespace(param_groups=[{"params": list(model.parameters()), "lr": 0.01, "weight_decay": 0.1}])
        model.weights[0].grad, model.weights[1].grad = Scalar(6), Scalar(8)
        with self.tracker(["--wandb_log_every", "2"]) as tracker:
            tracker.set_stage("base", model)
            self.assertEqual(tracker.batch_diagnostics(optimizer, "cpu"), {})
            tracker.log_batch({"total_loss": 3}, {}, 1, 1, 1, 1)
            diagnostics = tracker.batch_diagnostics(optimizer, "cpu")
            self.assertEqual(diagnostics["optimizer/parameter_norm"], 5)
            self.assertEqual(diagnostics["optimizer/grad_norm"], 10)
            tracker.log_batch({"total_loss": 2}, diagnostics, 1, 2, 1, 1)
            model.weights[0].requires_grad = False
            tracker.set_stage("rq", model)
        batches = [row for row in self.run.history if "base/train/batch/total_loss" in row]
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0]["global_step"], 2)
        self.assertEqual(self.run.summary["rq/model/trainable_parameters"], 1)
        self.assertEqual(self.run.watch.call_count, 2)
        self.run.unwatch.assert_called_once_with(model)

    def test_failure_and_interrupt_finalize_run(self):
        for exception, status in ((ValueError("failed"), "failed"), (KeyboardInterrupt(), "interrupted")):
            self.run = FakeRun()
            self.sdk.init.return_value = self.run
            with self.assertRaises(type(exception)):
                with self.tracker() as tracker:
                    tracker.set_stage("rq", phase="warmup")
                    raise exception
            self.assertEqual(self.run.summary["status"], status)
            self.assertEqual(self.run.summary["stage"], "rq")
            self.run.finish.assert_called_once_with(exit_code=1)

    def test_checkpoint_metadata_and_opt_in_upload(self):
        checkpoint = self.root / "best.pth"
        checkpoint.write_bytes(b"checkpoint")
        with self.tracker() as tracker:
            tracker.set_stage("base")
            tracker.record_files("best", [checkpoint], metadata={"epoch": 2})
        self.run.log_artifact.assert_not_called()
        metadata = self.run.summary["base/files/best"]
        self.assertEqual(metadata["epoch"], 2)
        self.assertEqual(metadata["files"][0]["bytes"], 10)
        with self.tracker(["--wandb_log_artifacts"]) as tracker:
            tracker.set_stage("rq")
            tracker.record_files("rq-codes", [checkpoint], kind="rq-codes")
        self.sdk.Artifact.assert_called_once()
        self.sdk.Artifact.return_value.add_file.assert_called_once_with(str(checkpoint.resolve()))
        self.run.log_artifact.assert_called_once()

    def test_cpu_and_gpu_memory_metrics(self):
        self.assertEqual(tracking.cuda_metrics("cpu"), {})
        fake_cuda = SimpleNamespace(**{name: Mock(return_value=3 * 1024 ** 2) for name in
                                    ("memory_allocated", "memory_reserved", "max_memory_allocated")})
        with patch.object(tracking.importlib, "import_module", return_value=SimpleNamespace(cuda=fake_cuda)):
            values = tracking.cuda_metrics("cuda:0")
        self.assertEqual(values["gpu/memory_allocated_mb"], 3)
        self.assertEqual(values["gpu/max_memory_allocated_mb"], 3)

    def test_invalid_frequency_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args(["--wandb_log_every", "0"])

    def test_actual_generation_evaluation_logs_averages_and_initial_phase(self):
        import numpy as np

        class Array:
            def __init__(self, data):
                self.data = np.asarray(data)

            @property
            def shape(self):
                return self.data.shape

            def to(self, device):
                return self

            def view(self, *shape):
                return Array(self.data.reshape(*shape))

            def masked_fill(self, mask, value):
                return self  # This fixture contains no padding.

            def unsqueeze(self, dim):
                return Array(np.expand_dims(self.data, dim))

            def cpu(self):
                return self

            def numpy(self):
                return self.data

            def __eq__(self, other):
                return Array(self.data == other)

            def __getitem__(self, index):
                return Array(self.data[index.data if isinstance(index, Array) else index])

            def __setitem__(self, index, value):
                self.data[index.data if isinstance(index, Array) else index] = value

        class GenerationModel:
            def eval(self):
                pass

            def train(self):
                pass

            def __call__(self, **kwargs):
                return None, None

        class FakeLoader(list):
            dataset = [0, 1]

        filename = ROOT / "generation/main.py"
        tree = ast.parse(filename.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
        ranked = Mock(side_effect=lambda flag, res, k: (flag, k, 1.2, 1.6, 1.8, 1.4, 0.4, 2, [], []))
        namespace = {"time": time, "torch": SimpleNamespace(no_grad=contextlib.nullcontext),
                     "tqdm": lambda data, **kw: data,
                     "inference_item_id": lambda *a, **kw: [[[0, 1, 2, 3]], [[0, 1, 2, 3]]],
                     "compute_metrics_from_res": lambda res: (0.8, 0.7), "print_all_metrics_new": ranked}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(filename), "exec"), namespace)
        batch = {"input_b_ids": Array([[0], [0]]), "user_id": Array([0, 1]),
                 "input_i_ids": Array([[[0, 1, 2, 3]], [[0, 1, 2, 3]]]),
                 "target_b_ids": Array([[0], [0]]),
                 "target_i_ids": Array([[[0, 1, 2, 3]], [[0, 1, 2, 3]]])}
        dataset = SimpleNamespace(item_pad_token=4, bundle_pad_token=1, data_name="poly")
        with self.tracker() as tracker:
            tracker.set_stage("generation")
            for epoch, split in ((0, "val"), (2, "val"), (1, "test")):
                value = namespace["evaluate"](GenerationModel(), FakeLoader([batch]), Array(np.zeros((4, 16))),
                                              "cpu", SimpleNamespace(info=lambda *a: None), dataset, tracker, epoch, split=split)
                self.assertEqual(value, 0.8)
        rows = [row for row in self.run.history if "generation/test/item_recall" in row or "generation/val/item_recall" in row]
        self.assertEqual([row["phase"] for row in rows], ["initial_validation", "validation", "final_test"])
        self.assertEqual(rows[-1]["generation/test/precision@1"], 0.6)
        self.assertEqual(rows[-1]["generation/test/ndcg@5"], 0.9)
        self.assertEqual(rows[-1]["generation/test/mean_jaccard@5"], 0.2)
        self.assertTrue(all(call.args[0] == "poly" for call in ranked.call_args_list))

    def test_actual_generation_loss_components_preserve_objective(self):
        filename = ROOT / "generation/model.py"
        tree = ast.parse(filename.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SetCriterion")
        namespace = {
            "nn": SimpleNamespace(Module=object, CrossEntropyLoss=lambda: None),
            "torch": SimpleNamespace(stack=lambda items: SimpleNamespace(mean=lambda: Scalar(sum(float(x) for x in items) / len(items)))),
            "F": SimpleNamespace(cross_entropy=lambda *a, **kw: SimpleNamespace(mean=lambda: Scalar(2)),
                                 mse_loss=lambda *a: Scalar(7)),
        }
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(filename), "exec"), namespace)
        criterion = namespace["SetCriterion"](SimpleNamespace(forward=lambda *a: [(0, 0)]))

        class Indexable:
            def __getitem__(self, index):
                return self

        inputs = [Indexable()] * 4
        original = criterion.forward(*inputs)
        loss, components = criterion.forward(*inputs, return_components=True)
        self.assertEqual(original.item(), 2)
        self.assertEqual(loss.item(), 2)
        self.assertEqual(components["cross_entropy"].item(), 2)
        self.assertEqual(components["feature_mse"].item(), 7)

    def test_actual_completion_loop_logs_both_stages_and_warmup_objective(self):
        # Execute the actual control flow with scalar model outputs. This catches
        # instrumentation mistakes such as resetting steps or logging total loss
        # as the optimization objective during VQ-only warmup.
        filename = ROOT / "completion/train_vq.py"
        module = ast.parse(filename.read_text(encoding="utf-8"))
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in
                   ("_train_epoch", "train", "_log_evaluation", "_select_checkpoint", "_report_final_test")]
        loop_class = ast.ClassDef(name="TrainingLoop", bases=[], keywords=[], body=methods, decorator_list=[])
        namespace = {"time": time, "os": os, "json": json, "math": math,
                     "torch": SimpleNamespace(is_tensor=lambda _: False), "write_log": lambda *a: None}

        class Progress:
            def __init__(self, data, **kw):
                self.data = data

            def __iter__(self):
                return iter(self.data)

            def set_postfix(self, values):
                pass

        namespace["tqdm"] = Progress
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop_class], type_ignores=[])), str(filename), "exec"), namespace)
        trainer = namespace["TrainingLoop"]()
        trainer.model = FakeModel()
        trainer.optimizer = SimpleNamespace(param_groups=[{"params": list(trainer.model.parameters()), "lr": 0.01}],
                                            zero_grad=lambda: None, step=lambda: None)
        trainer.epochs, trainer.val_epoch = 2, 1
        trainer.args = SimpleNamespace(vq_warmup_epochs=1)
        trainer.best_val_recall_10, trainer.best_val_ndcg_10, trainer.best_epoch = 0, 0, None
        trainer._init_optimizer = lambda: None
        def enter_rq():
            trainer.best_val_recall_10, trainer.best_val_ndcg_10, trainer.best_epoch = 0, 0, None
            trainer.best_recall_ckpt = "best_recall_model_rq.pth"
        trainer._enter_vq_stage = enter_rq
        trainer._save_checkpoint = Mock()
        trainer._load_checkpoint = Mock()
        trainer.save_codes = Mock()
        trainer._val_epoch = lambda: 0.25
        trainer.test = lambda *a: {metric: {k: 0.5 for k in (5, 10, 20, 40, 80)} for metric in ("recall", "ndcg")}
        trainer.output_dir, trainer.loss_path, trainer.metric_path = str(self.root), "loss.json", "metric.txt"
        tensor = SimpleNamespace(shape=(2,), to=lambda device: tensor)
        dataset = SimpleNamespace(train_loader=[[tensor]], val_loader=[], test_loader=[])
        trainer.device = "cpu"
        with self.tracker(["--wandb_watch", "none"]) as tracker:
            trainer.tracker = tracker
            trainer.train(dataset, run_stage1=True, run_stage2=True)
        rows = self.run.history
        batch_rows = [row for row in rows if "rq/train/batch/optimization_loss" in row]
        self.assertEqual([row["rq/train/batch/optimization_loss"] for row in batch_rows], [2, 10])
        self.assertEqual([row["phase"] for row in batch_rows], ["warmup", "finetune"])
        self.assertEqual(tracker.global_step, 4)
        self.assertTrue(any("base/val/recall@10" in row for row in rows))
        self.assertTrue(any("rq/test/ndcg@80" in row for row in rows))
        self.assertTrue(any(row.get("rq/val/code_collision_rate") == 0.25 for row in rows))
        self.assertTrue(any("base/train/epoch/total_loss" in row for row in rows))
        for stage in ("base", "rq"):
            periodic = [row for row in rows if f"{stage}/val/recall@10" in row]
            self.assertEqual(len(periodic), 2)
            self.assertTrue(all(f"{stage}/test/recall@10" in row and row["phase"] != "final_test"
                                for row in periodic))
            final = [row for row in rows if row["stage"] == stage and row["phase"] == "final_test"]
            self.assertEqual(len(final), 1)
            self.assertEqual(self.run.summary[f"{stage}/final/test/recall@10"], 0.5)
        trainer.save_codes.assert_called_once()


if __name__ == "__main__":
    unittest.main()
