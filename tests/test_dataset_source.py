"""Dataset resolution tests run without PyTorch, Kaggle credentials, or downloads."""

import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

import dataset_source as source
from experiment_tracking import add_tracking_arguments


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DatasetSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def dataset(self, relative, files=source.COMPLETION_FILES):
        folder = self.root / relative
        folder.mkdir(parents=True, exist_ok=True)
        for filename in files:
            (folder / filename).touch()
        return folder

    def parse_training_args(self, stage, arguments):
        # Execute the actual CLI function with its lightweight dependencies.
        # Importing the full training entry point would require torch/CUDA.
        filename = PROJECT_ROOT / stage / "main.py"
        module = ast.parse(filename.read_text(encoding="utf-8"))
        function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
        namespace = dict(
            argparse=argparse, yaml=yaml, os=os,
            DEFAULT_CONFIG=str(PROJECT_ROOT / "config.yaml"),
            DEFAULT_DATA_PATH=str(self.root),
            add_tracking_arguments=add_tracking_arguments,
            **{name: getattr(source, name) for name in (
                "add_dataset_arguments", "resolve_dataset_args", "needs_writable_output", "writable_rq_dir",
            )},
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(filename), "exec"), namespace)
        with patch.object(sys, "argv", [str(filename)] + arguments), contextlib.redirect_stdout(io.StringIO()):
            return namespace["parse_args"]()

    def test_kaggle_url_handle_and_version(self):
        for value, expected in (
            ("https://www.kaggle.com/datasets/owner/my-data?select=count.json", "owner/my-data"),
            ("https://kaggle.com/datasets/owner/my-data/versions/12/", "owner/my-data/versions/12"),
            (" owner/my-data ", "owner/my-data"),
        ):
            with self.subTest(value=value):
                self.assertEqual(source.parse_kaggle_handle(value), expected)

    def test_rejects_unsupported_links(self):
        for value in (
            "https://example.com/datasets/owner/slug",
            "https://www.kaggle.com/competitions/example",
            "https://www.kaggle.com/code/owner/notebook",
            "owner/slug/versions/zero", "owner", "../slug", "owner/slug/extra",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                source.parse_kaggle_handle(value)

    def test_legacy_direct_and_nested_layouts(self):
        folder = self.dataset("upload/wrapper/data/ifashion")
        for root in (folder, folder.parent, self.root):
            with self.subTest(root=root):
                self.assertEqual(source.find_dataset_dir(root, "ifashion", source.COMPLETION_FILES), folder)

    def test_folder_name_can_differ_from_profile(self):
        folder = self.dataset("upload/data/preprocessed")
        self.assertEqual(source.find_dataset_dir(self.root, "ifashion", source.COMPLETION_FILES), folder)

    def test_selects_profile_and_rejects_ambiguity(self):
        self.dataset("wrapper/poly")
        expected = self.dataset("wrapper/ifashion")
        self.assertEqual(source.find_dataset_dir(self.root, "ifashion", source.COMPLETION_FILES), expected)
        with self.assertRaisesRegex(ValueError, "Multiple datasets"):
            source.find_dataset_dir(self.root, "spotify", source.COMPLETION_FILES)

    def test_missing_files_reported(self):
        self.dataset("ifashion", ["count.json"])
        with self.assertRaisesRegex(ValueError, "missing.*item_cf_feature.pt"):
            source.find_dataset_dir(self.root, "ifashion", source.COMPLETION_FILES)

    def test_incomplete_profile_does_not_select_another_dataset(self):
        self.dataset("wrapper/ifashion", ["count.json"])
        self.dataset("wrapper/poly")
        with self.assertRaisesRegex(ValueError, "ifashion.*missing"):
            source.find_dataset_dir(self.root, "ifashion", source.COMPLETION_FILES)

    def test_no_count_and_nonexistent_root(self):
        with self.assertRaisesRegex(ValueError, "No CoGen dataset"):
            source.find_dataset_dir(self.root, "ifashion", source.COMPLETION_FILES)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            source.find_dataset_dir(self.root / "missing", "ifashion", source.COMPLETION_FILES)

    def test_missing_kagglehub_and_download_failure(self):
        with patch.object(source.importlib, "import_module", side_effect=ImportError):
            with self.assertRaisesRegex(ValueError, "pip install kagglehub"):
                source.download_kaggle_dataset("owner/slug")
        client = SimpleNamespace(dataset_download=lambda _: (_ for _ in ()).throw(RuntimeError("denied")))
        with patch.object(source.importlib, "import_module", return_value=client):
            with self.assertRaisesRegex(ValueError, "dataset permissions"):
                source.download_kaggle_dataset("owner/slug")

    def test_completion_url_uses_download_return_path_and_writable_output(self):
        folder = self.dataset("unexpected-wrapper/prepared")
        client = SimpleNamespace(dataset_download=lambda handle: str(self.root / "unexpected-wrapper"))
        with patch.object(source.importlib, "import_module", return_value=client), patch.object(source.Path, "cwd", return_value=self.root):
            args = self.parse_training_args("completion", [
                "--dataset-url", "https://www.kaggle.com/datasets/owner/slug", "--stage", "all", "--lr", "0.002",
            ])
        self.assertEqual(args.dataset_dir, str(folder))
        self.assertEqual(args.name, "ifashion")
        self.assertEqual(args.stage, "all")
        self.assertEqual(args.lr, 0.002)
        self.assertTrue(args.remote_dataset)
        self.assertNotIn(str(folder), args.output_dir)
        self.assertEqual(Path(args.output_dir).parts[-2:], ("ifashion", "pt"))

    def test_existing_local_config_and_output_override(self):
        folder = self.dataset("ifashion")
        args = self.parse_training_args("completion", ["--data_path", str(self.root)])
        self.assertEqual(args.output_dir, str(folder / "pt"))
        args = self.parse_training_args("completion", [
            "--data-path", str(folder), "--output_dir", str(self.root / "custom"),
        ])
        self.assertEqual(args.output_dir, str(self.root / "custom"))

    def test_generation_url_in_data_path_and_rq_override(self):
        folder = self.dataset("nested/ifashion", source.GENERATION_FILES)
        with patch.object(source, "download_kaggle_dataset", return_value=self.root):
            args = self.parse_training_args("generation", [
                "--data_path", "https://www.kaggle.com/datasets/owner/slug", "--rq-dir", str(self.root / "export"),
            ])
        self.assertEqual(args.dataset_dir, str(folder))
        self.assertEqual(source.artifact_path(args, args.item_ids_file), str(self.root / "export" / "item_ids.pt"))

    def test_base_checkpoint_cli_is_independent_of_output_dir(self):
        folder = self.dataset("ifashion")
        default = self.parse_training_args("completion", ["--data_path", str(folder), "--stage", "rq"])
        self.assertIsNone(default.base_checkpoint)
        self.assertEqual(default.rq_chunk_size, 1024)
        checkpoint = str(self.root / "input-models" / "custom-base.pth")
        output = str(self.root / "rq-output")
        args = self.parse_training_args("completion", [
            "--data_path", str(folder), "--stage", "rq", "--base_checkpoint", checkpoint, "--output_dir", output,
            "--rq-chunk-size", "256",
        ])
        self.assertEqual(args.base_checkpoint, checkpoint)
        self.assertEqual(args.output_dir, output)
        self.assertEqual(args.rq_chunk_size, 256)

    def test_rq_distance_chunk_size_must_be_positive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse_training_args("completion", ["--rq_chunk_size", "0"])

    def test_base_checkpoint_cli_overrides_yaml_and_supports_legacy_rq(self):
        folder = self.dataset("ifashion")
        config = self.root / "custom.yaml"
        config.write_text(yaml.safe_dump({"ifashion": {"base_checkpoint": "from-yaml.pth"}}))
        args = self.parse_training_args("completion", [
            "--data_path", str(folder), "--train_vq", "--config", str(config), "--base-checkpoint", "from-cli.pth",
        ])
        self.assertEqual(args.base_checkpoint, "from-cli.pth")

    def test_base_checkpoint_rejects_base_and_all_stages(self):
        for stage in ("base", "all"):
            with self.subTest(stage=stage), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse_training_args("completion", ["--stage", stage, "--base_checkpoint", "model.pth"])

    def test_artifact_generated_then_dataset_fallback(self):
        args = SimpleNamespace(dataset_dir=str(self.root / "input"), name="ifashion", remote_dataset=True,
                               item_ids_file="pt/item_ids.pt", rq_dir=None)
        export = self.root / "export"
        export.mkdir()
        with patch.object(source, "writable_rq_dir", return_value=str(export)):
            self.assertEqual(source.artifact_path(args, "pt/item_ids.pt"), str(self.root / "input/pt/item_ids.pt"))
            (export / "item_ids.pt").touch()
            self.assertEqual(source.artifact_path(args, "pt/item_ids.pt"), str(export / "item_ids.pt"))

    def test_generation_loader_reads_all_files_from_resolved_folder(self):
        folder = self.dataset("renamed", source.GENERATION_FILES)
        (folder / "count.json").write_text(json.dumps({"#U": 1, "#B": 1, "#I": 4}))
        (folder / "bi_full.txt").write_text("0, 0, 1, 2, 3\n")
        (folder / "user_bundle_train.txt").write_text("0 0\n")
        (folder / "user_bundle_test.txt").write_text("0 0\n")
        spec = importlib.util.spec_from_file_location("dataset_gene_test", PROJECT_ROOT / "generation/dataset_gene.py")
        module = importlib.util.module_from_spec(spec)
        torch_stub = SimpleNamespace()
        with patch.dict(sys.modules, {"torch": torch_stub, "torch.utils.data": SimpleNamespace(Dataset=object)}):
            spec.loader.exec_module(module)
            dataset = module.BundleBertDataset("ifashion", data_dir=str(folder))
            test_dataset = module.BundleBertDataset("ifashion", phase="test", data_dir=str(folder))
        self.assertEqual(dataset.bundle_item_dict[0], [0, 1, 2, 3])
        self.assertEqual(dataset.train_dict[0], [0])
        self.assertEqual(dataset.test_dict, {})
        self.assertEqual(test_dataset.test_dict[0], [0])
        self.assertEqual(len(dataset), 1)

    def test_completion_loader_and_features_use_resolved_folder(self):
        folder = self.dataset("renamed")
        (folder / "count.json").write_text(json.dumps({"#U": 1, "#B": 1, "#I": 4}))
        for filename in source.COMPLETION_FILES:
            if filename.startswith("bi_"):
                (folder / filename).write_text("0, 0, 1\n")
        spec = importlib.util.spec_from_file_location("dataset_comp_test", PROJECT_ROOT / "completion/dataset_comp.py")
        module = importlib.util.module_from_spec(spec)
        loaded = []
        torch_stub = SimpleNamespace(device=object, load=lambda path, **kw: loaded.append(path))
        functional_stub = SimpleNamespace()
        torch_stub.nn = SimpleNamespace(functional=functional_stub)
        # Keep dependency imports outside patch.dict's module-cache rollback.
        importlib.import_module("numpy")
        importlib.import_module("scipy.sparse")
        stubs = {
            "torch": torch_stub, "torch.nn": torch_stub.nn, "torch.nn.functional": functional_stub,
            "torch.utils.data": SimpleNamespace(Dataset=object, DataLoader=lambda *a, **kw: None),
        }
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
            args = SimpleNamespace(dataset_dir=str(folder), data_path="unused", batch_size=1,
                                   bundle_ratio=0.5, bundle_augment="IR", num_token=200)
            dataset = module.BundleDataset(args, "ifashion", device="cpu")
            module.get_features("unused", "ifashion", "cpu", dataset_dir=str(folder))
        self.assertEqual(dataset.num_items, 4)
        self.assertEqual(len(dataset.bundle_train_data), 1)
        self.assertEqual([Path(path).parent for path in loaded], [folder] * 3)
        self.assertEqual([Path(path).name for path in loaded],
                         ["content_feature.pt", "description_feature.pt", "item_cf_feature.pt"])


if __name__ == "__main__":
    unittest.main()
