"""Regression tests execute the real selection loops using lightweight model/IO doubles."""

import ast
from collections import defaultdict
from datetime import datetime
import copy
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


ROOT = Path(__file__).resolve().parents[1]


def source_nodes(relative, names):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    return [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]


def execute(nodes, namespace):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "<training-source>", "exec"), namespace)
    return namespace


class Tracker:
    enabled = False

    def __init__(self):
        self.stage, self.phase = "generation", "train"
        self.summaries, self.history = {}, []

    def set_stage(self, stage, model=None, phase="train"):
        self.stage, self.phase = stage, phase

    def summary(self, values):
        self.summaries.update({f"{self.stage}/{key}": value for key, value in values.items()})

    def log(self, values, **kwargs):
        self.history.append((self.stage, values, kwargs))

    def record_files(self, *args, **kwargs):
        pass

    def config(self, values):
        pass

    def model_info(self, model):
        pass

    def optimizer_info(self, optimizer):
        pass

    def batch_diagnostics(self, *args):
        return {}

    def log_batch(self, *args):
        pass


class Model:
    def __init__(self):
        self.epoch = 0
        self.loaded = []

    def state_dict(self):
        return {"epoch": self.epoch}

    def load_state_dict(self, state, **kwargs):
        self.epoch = state["epoch"]
        self.loaded.append(self.epoch)

    def train(self):
        pass


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.saved = []
        self.events = []
        self.tracker = Tracker()
        self.model = Model()

        def save(checkpoint, path):
            Path(path).write_text(json.dumps(checkpoint))
            self.saved.append(copy.deepcopy(checkpoint))

        def load(path, **kwargs):
            return json.loads(Path(path).read_text())

        self.torch = SimpleNamespace(save=save, load=load, is_tensor=lambda _: False)

    def completion(self, validation, interval=1):
        cls = source_nodes("completion/train_vq.py", {"Trainer"})[0]
        keep = {"train", "_select_checkpoint", "_report_final_test", "_log_evaluation", "_save_checkpoint", "_load_checkpoint"}
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in keep]
        namespace = execute([cls, *source_nodes("completion/train_vq.py", {"write_log"})],
                            {"torch": self.torch, "time": time, "math": math, "os": os,
                             "json": json, "datetime": datetime})
        trainer = namespace["Trainer"]()
        trainer.model, trainer.tracker, trainer.device = self.model, self.tracker, "cpu"
        trainer.optimizer = SimpleNamespace(state_dict=lambda: {})
        trainer.epochs, trainer.val_epoch = len(validation), interval
        trainer.args = SimpleNamespace(vq_warmup_epochs=0)
        trainer.output_dir, trainer.loss_path, trainer.metric_path = str(self.folder), "loss.json", "metrics.txt"
        trainer._init_optimizer = lambda: None

        def train_epoch(loader, use_vq, epoch, **kwargs):
            self.model.epoch = epoch
            return {"total_loss": 1.0}

        def evaluate(loader, use_vq):
            self.events.append((self.tracker.stage, loader, self.model.epoch))
            # The held-out test trend deliberately prefers the OTHER epoch.
            recall, ndcg = validation[self.model.epoch - 1] if loader == "val" else (1 / self.model.epoch, 0.99)
            return {metric: {k: value for k in (5, 10, 20, 40, 80)}
                    for metric, value in (("recall", recall), ("ndcg", ndcg))}

        def enter_rq():
            trainer._load_checkpoint("best_recall_model.pth", required=True)
            trainer.best_recall_ckpt = "best_recall_model_rq.pth"
            trainer.best_val_recall_10, trainer.best_val_ndcg_10, trainer.best_epoch = 0.0, 0.0, None

        trainer._train_epoch, trainer.test, trainer._enter_vq_stage = train_epoch, evaluate, enter_rq
        trainer.save_codes = lambda: self.events.append(("rq", "export", self.model.epoch))
        trainer._val_epoch = lambda: 0
        dataset = SimpleNamespace(train_loader="train", val_loader="val", test_loader="test")
        return trainer, dataset

    def test_completion_logs_periodic_test_selects_validation_and_tests_restored_model(self):
        trainer, data = self.completion([(0.2, 0.1), (0.8, 0.5), (0.4, 0.3)])
        trainer.train(data, run_stage1=True, run_stage2=True)
        for stage in ("base", "rq"):
            events = [event for event in self.events if event[0] == stage and event[1] != "export"]
            self.assertEqual(events, [(stage, "val", 1), (stage, "test", 1),
                                      (stage, "val", 2), (stage, "test", 2),
                                      (stage, "val", 3), (stage, "test", 3), (stage, "test", 2)])
            checkpoint = json.loads((self.folder / ("best_recall_model.pth" if stage == "base" else "best_recall_model_rq.pth")).read_text())
            self.assertEqual(checkpoint["model_state_dict"]["epoch"], 2)
            self.assertEqual(checkpoint["selection_split"], "val")
            self.assertEqual(checkpoint["best_val_recall_10"], 0.8)
            periodic = [values for current, values, _ in self.tracker.history
                        if current == stage and "val/recall@10" in values]
            self.assertEqual(len(periodic), 3)
            self.assertTrue(all("test/ndcg@80" in values for values in periodic))
            final = [(values, kwargs) for current, values, kwargs in self.tracker.history
                     if current == stage and kwargs.get("phase") == "final_test"]
            self.assertEqual(len(final), 1)
            self.assertEqual(final[0][0]["test/recall@10"], 0.5)
            self.assertEqual(final[0][1]["epoch"], 2)
            self.assertEqual(self.tracker.summaries[f"{stage}/final/test/recall@10"], 0.5)
        self.assertEqual(self.events[-1], ("rq", "export", 2))
        self.assertEqual(self.tracker.summaries["rq/best/val/recall@10"], 0.8)
        # Periodic test prefers epoch 1, while val selects epoch 2 in both stages.
        self.assertEqual([checkpoint["model_state_dict"]["epoch"] for checkpoint in self.saved], [1, 2, 1, 2])
        lines = (self.folder / "metrics.txt").read_text().splitlines()
        self.assertEqual(sum("Val:" in line for line in lines), 30)
        self.assertEqual(sum("Test:" in line for line in lines), 40)

    def test_completion_tiebreaker_uses_validation_ndcg(self):
        trainer, data = self.completion([(0.5, 0.1), (0.5, 0.3), (0.5, 0.2)])
        trainer.train(data)
        self.assertEqual(trainer.best_epoch, 2)
        self.assertEqual(self.events[-1], ("base", "test", 2))

    def test_completion_saves_zero_score_and_evaluates_last_epoch(self):
        trainer, data = self.completion([(0, 0), (0, 0)], interval=10)
        trainer.train(data)
        self.assertEqual(trainer.best_epoch, 2)
        self.assertEqual(self.events, [("base", "val", 2), ("base", "test", 2), ("base", "test", 2)])
        self.assertEqual(len(self.saved), 1)

    def test_completion_first_zero_checkpoint_survives_equal_scores(self):
        trainer, data = self.completion([(0, 0), (0, 0)])
        trainer.train(data)
        self.assertEqual(trainer.best_epoch, 1)
        self.assertEqual(len(self.saved), 1)

    def test_completion_rejects_legacy_checkpoint_and_nonfinite_validation(self):
        trainer, data = self.completion([(float("nan"), 0)])
        with self.assertRaisesRegex(ValueError, "finite"):
            trainer.train(data)
        self.assertFalse(any(loader == "test" for _, loader, _ in self.events))
        for marker in ({}, {"selection_split": "test"}):
            (self.folder / "old.pth").write_text(json.dumps({"model_state_dict": {"epoch": 99}, **marker}))
            with self.assertRaisesRegex(ValueError, "validation-selected"):
                trainer._load_checkpoint("old.pth", required=True)
        self.assertEqual(self.model.loaded, [])

    def generation(self, scores, interval=1):
        # The tensor double represents correctly shaped fixture batches; these
        # tests exercise model selection and checkpoint ordering, not gradients.
        class Tensor:
            shape = (1, 1)

            def to(self, *args):
                return self

            def view(self, *args):
                return self

            def masked_fill(self, *args):
                return self

            def unsqueeze(self, *args):
                return self

            def __getitem__(self, key):
                return self

            def __setitem__(self, key, value):
                pass

            def __eq__(self, key):
                return self

        class Loss:
            def item(self):
                return 1.0

            def backward(self):
                pass

        model = self.model
        model.to = lambda *a: model
        model.parameters = lambda: [SimpleNamespace(requires_grad=True)]
        model.get_item_embedding_with_mask = lambda *a: Tensor()

        class CallableModel:
            def __getattr__(self, name):
                return getattr(model, name)

            def __call__(self, **kwargs):
                return None, None

            def to(self, *args):
                return self

        class Dataset:
            user_num, bundle_num, item_num = 1, 3, 4
            max_len, max_len_target, item_pad_token, bundle_pad_token = 100, 10, 4, 3
            validation_file = "validation.txt"

            def __init__(inner, data_name, phase, **kwargs):
                inner.phase = phase
                self.events.append(("dataset", phase, model.epoch))

            def __len__(self):
                return 1

        class Loader(list):
            def __init__(self, dataset, **kwargs):
                super().__init__([{key: Tensor() for key in
                                  ("input_b_ids", "input_i_ids", "target_i_ids", "user_id")}])
                self.dataset = dataset

        class Progress:
            def __init__(self, loader, **kwargs):
                self.loader = loader

            def __iter__(self):
                return iter(self.loader)

            def set_postfix(self, *args):
                pass

        def step():
            model.epoch += 1

        optimizer = SimpleNamespace(zero_grad=lambda: None, step=step)
        criterion = lambda *a, **kw: (Loss(), {"cross_entropy": Loss(), "feature_mse": Loss()})
        corpus_path = self.folder / "item_ids.pt"
        corpus_path.touch()
        original_load = self.torch.load
        self.torch.load = lambda path, **kw: Tensor() if Path(path) == corpus_path else original_load(path, **kw)

        def evaluate(current_model, loader, corpus, device, logger, dataset, tracker, epoch, split):
            self.events.append(("eval", split, model.epoch))
            if split == "val":
                return 0.0 if epoch == 0 else scores[epoch - 1]
            return 1 / model.epoch

        namespace = execute(source_nodes("generation/main.py", {"run_training"}), {
            "os": os, "time": time, "math": math, "datetime": SimpleNamespace(datetime=SimpleNamespace(now=lambda: "now")),
            "setup_logger": lambda *a: SimpleNamespace(info=lambda *a: None), "set_seed": lambda *a: None,
            "BundleBertDataset": Dataset, "DataLoader": Loader, "torch": self.torch,
            "artifact_path": lambda args, filename: str(corpus_path), "PBS_Gen": lambda *a: CallableModel(),
            "SetHungarianMatcher": lambda: None, "SetCriterion": lambda *a: criterion,
            "AdamW": lambda **kw: optimizer, "evaluate": evaluate, "tqdm": Progress,
        })
        args = SimpleNamespace(epochs=len(scores), val_epoch=interval, checkpoint_dir=str(self.folder), seed=40,
                               name="ifashion", dataset_dir=str(self.folder), validation_file=None, num_workers=0,
                               batch_size=1, item_ids_file="item_ids.pt", codebook_file="codebooks.pt",
                               aggerator_file="bundle_pool.pt", lr=0.01, weight_decay=0, note="")
        namespace["run_training"](args, "cpu", self.tracker)

    def test_generation_chooses_validation_and_loads_test_only_after_restore(self):
        self.generation([0.2, 0.8, 0.1])
        self.assertEqual([event for event in self.events if event[0] == "eval"],
                         [("eval", "val", 0), ("eval", "val", 1), ("eval", "val", 2),
                          ("eval", "val", 3), ("eval", "test", 2)])
        self.assertEqual([event for event in self.events if event[:2] == ("dataset", "test")], [("dataset", "test", 2)])
        self.assertEqual(self.model.loaded, [2])
        self.assertEqual(self.saved[-1]["selection_split"], "val")
        self.assertEqual(self.saved[-1]["best_val_item_recall"], 0.8)
        self.assertEqual(self.tracker.summaries["generation/best/val/item_recall"], 0.8)

    def test_generation_zero_score_and_final_epoch_outside_interval(self):
        self.generation([0, 0], interval=10)
        self.assertEqual(self.saved[-1]["epoch"], 2)
        self.assertEqual(self.events[-1], ("eval", "test", 2))

    def test_generation_does_not_overwrite_first_zero_or_equal_best(self):
        self.generation([0, 0])
        self.assertEqual(len(self.saved), 1)
        self.assertEqual(self.saved[0]["epoch"], 1)
        self.assertEqual(self.events[-1], ("eval", "test", 1))

    def test_generation_nonfinite_validation_never_opens_test(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.generation([float("nan")])
        self.assertFalse(any(event[1] == "test" for event in self.events))


class GenerationValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        (self.folder / "count.json").write_text(json.dumps({"#U": 2, "#B": 3, "#I": 4}))
        (self.folder / "bi_full.txt").write_text("0, 0, 1, 2, 3\n1, 0, 1, 2, 3\n2, 0, 1, 2, 3\n")
        (self.folder / "user_bundle_train.txt").write_text("0 0\n")
        namespace = execute(source_nodes("generation/dataset_gene.py", {"validate_validation_split", "BundleBertDataset"}),
                            {"os": os, "json": json, "defaultdict": defaultdict, "Dataset": object,
                             "torch": SimpleNamespace(tensor=lambda data, **kw: data, long=None)})
        self.Dataset = namespace["BundleBertDataset"]

    def test_separate_validation_targets_and_train_only_history_without_test_file(self):
        (self.folder / "user_bundle_valid.txt").write_text("0 1\n")
        data = self.Dataset("ifashion", phase="valid", data_dir=str(self.folder))
        self.assertEqual(data.users, [0])
        sample = data[0]
        self.assertEqual(sample["target_b_ids"][0], 1)
        self.assertEqual(sample["input_b_ids"][0], 0)
        self.assertEqual(data.test_dict, {})

    def test_missing_validation_never_falls_back_to_test(self):
        (self.folder / "user_bundle_test.txt").write_text("0 2\n")
        with self.assertRaisesRegex(FileNotFoundError, "validation_file"):
            self.Dataset("ifashion", phase="valid", data_dir=str(self.folder))
        with self.assertRaisesRegex(ValueError, "must not point to the test"):
            self.Dataset("ifashion", phase="valid", data_dir=str(self.folder), validation_file="user_bundle_test.txt")

    def test_empty_overlapping_and_malformed_validation_fail(self):
        path = self.folder / "user_bundle_valid.txt"
        for content, message in (("", "empty"), ("0 0\n", "overlap"), ("bad row\n", "Invalid interaction"),
                                 ("0 9\n", "Out-of-range")):
            path.write_text(content)
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, message):
                self.Dataset("ifashion", phase="valid", data_dir=str(self.folder))

    def test_custom_validation_path_and_val_alias(self):
        external = self.folder / "heldout.txt"
        external.write_text("0 1\n")
        data = self.Dataset("ifashion", phase="valid", data_dir=str(self.folder), validation_file=str(external))
        self.assertEqual(data.validation_file, str(external))
        external.rename(self.folder / "user_bundle_val.txt")
        data = self.Dataset("ifashion", phase="valid", data_dir=str(self.folder))
        self.assertEqual(data.target_dict[0], [1])


if __name__ == "__main__":
    unittest.main()
