"""Exercise real RQ checkpoint loading without PyTorch or a Kaggle session."""

import ast
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]


class BaseCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "rq-output"
        self.output.mkdir()
        self.input = self.root / "input models" / "custom-base.pth"
        self.input.parent.mkdir()
        self.input.write_bytes(b"input checkpoint")
        (self.output / "best_recall_model.pth").touch()
        self.torch = SimpleNamespace(load=Mock(return_value={"model_state_dict": {"weight": 123}, "epoch": 4,
                                                           "selection_split": "val"}))

        # Only checkpoint loading and RQ stage setup are under test. Tensor
        # operations are supplied by doubles; the production methods run intact.
        module = ast.parse((ROOT / "completion/train_vq.py").read_text(encoding="utf-8"))
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in
                    ("_enter_vq_stage", "_load_checkpoint")]
        component = SimpleNamespace(named_parameters=lambda: [])
        component.to = lambda device: component
        namespace = {"os": os, "torch": self.torch,
                     "Quantize__share": lambda *args, **kwargs: component,
                     "nn": SimpleNamespace(ModuleList=lambda modules: component),
                     "TransformerEncoder": lambda **kwargs: component}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<trainer-source>", "exec"), namespace)
        self.trainer = namespace["Trainer"]()
        self.trainer.args = SimpleNamespace(base_checkpoint=str(self.input), num_emb_list=[4], rq_depth=1,
                                            e_dim=2, num_token=4, residual=False)
        self.trainer.output_dir, self.trainer.device, self.trainer.K = str(self.output), "cpu", 1
        self.trainer.model = SimpleNamespace(load_state_dict=Mock(), named_parameters=lambda: [])
        self.trainer.tracker = SimpleNamespace(summary=Mock())
        self.trainer._initialize_codebook = Mock()
        self.trainer._init_optimizer = Mock()
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_explicit_base_file_overrides_existing_output_checkpoint(self):
        self.trainer._enter_vq_stage()
        self.torch.load.assert_called_once_with(str(self.input), map_location="cpu")
        self.trainer.model.load_state_dict.assert_called_once_with({"weight": 123}, strict=False)
        self.assertEqual(self.trainer.output_dir, str(self.output))
        self.assertEqual(self.input.read_bytes(), b"input checkpoint")
        self.trainer.tracker.summary.assert_called_once_with({"checkpoint/loaded_path": str(self.input),
                                                             "checkpoint/loaded_epoch": 5})

    def test_omitted_base_checkpoint_preserves_legacy_output_lookup(self):
        del self.trainer.args.base_checkpoint
        self.trainer._enter_vq_stage()
        self.torch.load.assert_called_once_with(str(self.output / "best_recall_model.pth"), map_location="cpu")

    def test_relative_base_path_is_relative_to_cwd_not_output_dir(self):
        self.trainer.args.base_checkpoint = os.path.relpath(self.input, Path.cwd())
        self.trainer._enter_vq_stage()
        self.torch.load.assert_called_once_with(str(self.input), map_location="cpu")

    def test_bad_explicit_path_never_falls_back_to_existing_default(self):
        for path in (self.root / "missing.pth", self.input.parent):
            self.trainer.args.base_checkpoint = str(path)
            with self.subTest(path=path), self.assertRaisesRegex(FileNotFoundError, "base_checkpoint"):
                self.trainer._enter_vq_stage()
        self.torch.load.assert_not_called()
        self.trainer._initialize_codebook.assert_not_called()

    def test_rq_checkpoint_reload_still_uses_output_dir(self):
        checkpoint = self.output / "best_recall_model_rq.pth"
        checkpoint.touch()
        self.trainer._load_checkpoint("best_recall_model_rq.pth", required=True)
        self.torch.load.assert_called_once_with(str(checkpoint), map_location="cpu")

    def test_explicit_checkpoint_does_not_bypass_validation_selection(self):
        for marker in (None, "test"):
            checkpoint = {"model_state_dict": {"weight": 123}, "epoch": 4}
            if marker is not None:
                checkpoint["selection_split"] = marker
            self.torch.load.return_value = checkpoint
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "validation-selected"):
                self.trainer._enter_vq_stage()
        self.trainer.model.load_state_dict.assert_not_called()
        self.trainer._initialize_codebook.assert_not_called()


if __name__ == "__main__":
    unittest.main()
