"""Real PyTorch regression tests for shared RQ and base-to-RQ initialization."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import numpy as np
    ROOT = Path(__file__).resolve().parents[1]
    with patch.object(sys, "path", [str(ROOT / "completion"), *sys.path]):
        from modules.vq import Quantize__share
        from modules.dmbr import DMBR
        from train_vq import Trainer


@unittest.skipIf(torch is None, "requires PyTorch and the project's training dependencies")
class SharedRQRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        np.random.seed(7)

    def test_reported_configuration_constructs_integer_embedding_sizes(self):
        quantizer = Quantize__share([4096, 4096, 4096, 4096], 3, 64)
        self.assertEqual(quantizer.K, 4)
        self.assertEqual(quantizer.codebook_size, 4096)
        self.assertEqual(len(quantizer.rqs.vq_layers), 3)
        for layer in quantizer.rqs.vq_layers:
            self.assertEqual(layer.embeddings.num_embeddings, 4096)
            self.assertEqual(tuple(layer.embeddings.weight.shape), (4096, 64))

    def test_invalid_shared_codebook_configurations_fail_clearly(self):
        for sizes, depth, dim in (([], 3, 64), ([4, 8, 4, 4], 3, 64), ([0] * 4, 3, 64),
                                  ([4.5] * 4, 3, 64), ([True] * 4, 3, 64), ([4] * 4, 0, 64),
                                  ([4] * 4, 3, 0)):
            with self.subTest(sizes=sizes, depth=depth, dim=dim), self.assertRaises(ValueError):
                Quantize__share(sizes, depth, dim)

    def test_quantization_shapes_mask_and_gradients(self):
        quantizer = Quantize__share([8] * 4, 3, 4)
        features = torch.randn(6, 4, 4, requires_grad=True)
        mask = torch.tensor([False, True, False, False, True, False])
        quantized, ids, loss = quantizer(features, mask)
        self.assertEqual(tuple(quantized.shape), (6, 4, 4))
        self.assertEqual(tuple(ids.shape), (6, 4, 3))
        self.assertTrue(torch.all(ids[mask] == -1))
        self.assertTrue(torch.all(quantized[mask] == 0))
        self.assertTrue(torch.all((ids[~mask] >= 0) & (ids[~mask] < 8)))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        for layer in quantizer.rqs.vq_layers:
            self.assertIsNotNone(layer.embeddings.weight.grad)
            self.assertTrue(torch.isfinite(layer.embeddings.weight.grad).all())

    def _run_base_to_rq(self, device):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(num_emb_list=[4] * 4, rq_depth=3, e_dim=64,
                                   cl_alpha=0.0, cl_temp=0.1, bundle_augment="IR", residual=False,
                                   num_token=4, lr=1e-3, epochs=1, batch_size=2, num_workers=0,
                                   weight_decay=1e-5, val_epoch=2, output_dir=str(Path(folder) / "rq"), name="fixture",
                                   base_checkpoint=str(Path(folder) / "base.pth"), rq_chunk_size=3)
            features = (torch.randn(12, 8, device=device), torch.randn(12, 10, device=device),
                        torch.randn(12, 64, device=device))
            base = DMBR(args, device, features=features).to(device)
            torch.save({"model_state_dict": base.state_dict(), "epoch": 0, "selection_split": "val"},
                       args.base_checkpoint)
            model = DMBR(args, device, features=features).to(device)
            trainer = Trainer(args, model, device)
            trainer._enter_vq_stage()
            self.assertEqual(model.quantize.distance_chunk_size, 3)
            self.assertTrue(all(layer.distance_chunk_size == 3 for layer in model.quantize.rqs.vq_layers))

            self.assertTrue(all(not parameter.requires_grad for parameter in model.encoder.parameters()))
            self.assertTrue(all(not parameter.requires_grad for parameter in model.decoder.parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in model.quantize.parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in model.bundle_pool.parameters()))
            frozen_encoder = {key: value.clone() for key, value in model.encoder.state_dict().items()}

            seq = torch.tensor([[0, 1, 2, 12], [3, 4, 5, 12]], device=device)
            full = torch.zeros(2, 12, device=device)
            full[0, :3] = 1
            full[1, 3:6] = 1
            batch = [torch.tensor([0, 1], device=device), full, seq, full, seq]
            # Exercise both VQ-only warmup and the subsequent full objective.
            for warmup in (True, False):
                trainer.optimizer.zero_grad()
                total, bundle, contrastive, vq = model(batch, use_vq=True)
                self.assertTrue(all(torch.isfinite(value) for value in (total, bundle, contrastive, vq)))
                (vq if warmup else total).backward()
                self.assertTrue(any(parameter.grad is not None for parameter in model.quantize.parameters()))
                if not warmup:
                    self.assertTrue(any(parameter.grad is not None for parameter in model.bundle_pool.parameters()))
                trainer.optimizer.step()

            for key, value in model.encoder.state_dict().items():
                self.assertTrue(torch.equal(value, frozen_encoder[key]))
            quantized, ids = model.get_indices()
            self.assertEqual(tuple(quantized.shape), (12, 4, 64))
            self.assertEqual(tuple(ids.shape), (12, 4, 3))
            logits = model.evaluate(None, (batch[0], full, seq), use_vq=True)
            self.assertEqual(tuple(logits.shape), (2, 12))
            self.assertTrue(torch.isfinite(logits).all())
            trainer.save_codes()
            codebooks = torch.load(Path(args.output_dir) / "codebooks.pt", map_location="cpu")
            exported_ids = torch.load(Path(args.output_dir) / "item_ids.pt", map_location="cpu")
            self.assertEqual(tuple(codebooks.shape), (3, 4, 64))
            self.assertEqual(tuple(exported_ids.shape), (12, 4, 3))
            self.assertTrue((Path(args.output_dir) / "bundle_pool.pt").is_file())

    def test_base_checkpoint_to_rq_warmup_training_and_export_on_cpu(self):
        self._run_base_to_rq(torch.device("cpu"))

    def test_full_base_and_rq_training_preserves_validation_selection(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            device = torch.device("cpu")
            args = SimpleNamespace(num_emb_list=[4] * 4, rq_depth=2, e_dim=64,
                                   cl_alpha=0.0, cl_temp=0.1, bundle_augment="IR", residual=False,
                                   num_token=4, lr=1e-3, epochs=2, batch_size=2, num_workers=0,
                                   weight_decay=1e-5, val_epoch=1, output_dir=folder, name="fixture",
                                   base_checkpoint=None, rq_chunk_size=7, vq_warmup_epochs=1)
            features = (torch.randn(96, 8), torch.randn(96, 10), torch.randn(96, 64))
            model = DMBR(args, device, features=features)
            trainer = Trainer(args, model, device)
            indices = torch.tensor([0, 1])
            train_seq = torch.tensor([[0, 1, 2, 96], [3, 4, 5, 96]])
            full = torch.zeros(2, 96)
            full[0, :3], full[1, 3:6] = 1, 1

            def evaluation_batch(start):
                seq = torch.tensor([[start, start + 1, 96, 96], [start + 2, start + 3, 96, 96]])
                inputs, targets = torch.zeros(2, 96), torch.zeros(2, 96)
                inputs[0, start:start + 2], inputs[1, start + 2:start + 4] = 1, 1
                targets[0, start + 4], targets[1, start + 5] = 1, 1
                return indices, inputs, seq, targets

            data = SimpleNamespace(train_loader=[(indices, full, train_seq, full, train_seq)],
                                   val_loader=[evaluation_batch(6)], test_loader=[evaluation_batch(12)])
            with patch.object(trainer, "test", wraps=trainer.test) as evaluate:
                result = trainer.train(data, run_stage1=True, run_stage2=True)
            expected = [data.val_loader, data.test_loader, data.val_loader, data.test_loader, data.test_loader] * 2
            self.assertEqual(len(evaluate.call_args_list), len(expected))
            self.assertTrue(all(call.args[0] is loader for call, loader in zip(evaluate.call_args_list, expected)))
            self.assertTrue(all(np.isfinite(value) for value in result))
            for filename, stage in (("best_recall_model.pth", "base"), ("best_recall_model_rq.pth", "rq")):
                checkpoint = torch.load(Path(folder) / filename, map_location="cpu")
                self.assertEqual(checkpoint["selection_split"], "val")
                self.assertEqual(checkpoint["stage"], stage)
                self.assertIn("best_val_recall_10", checkpoint)
                self.assertIn("val/recall@10", checkpoint["selection_metric"])
                self.assertNotIn("best_test_recall_10", checkpoint)
            selected_rq = torch.load(Path(folder) / "best_recall_model_rq.pth", map_location="cpu")
            exported = torch.load(Path(folder) / "codebooks.pt", map_location="cpu")
            for index, layer in enumerate(model.quantize.rqs.vq_layers):
                torch.testing.assert_close(exported[index], layer.embeddings.weight)
                key = f"quantize.rqs.vq_layers.{index}.embeddings.weight"
                torch.testing.assert_close(exported[index], selected_rq["model_state_dict"][key])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_base_checkpoint_to_rq_warmup_training_and_export_on_cuda(self):
        self._run_base_to_rq(torch.device("cuda:0"))


if __name__ == "__main__":
    unittest.main()
