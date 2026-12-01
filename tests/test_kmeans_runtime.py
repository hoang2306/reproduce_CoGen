"""Numerical, gradient and CUDA memory regressions for chunked RQ distances."""

from pathlib import Path
import sys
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
        from modules.kmeans import Kmeans, nearest_centroid_indices
        from modules.vq import Quantize__share, VectorQuantizer


@unittest.skipIf(torch is None, "requires PyTorch")
class ChunkedKmeansTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        np.random.seed(31)

    def test_chunked_assignments_match_original_broadcast_on_cpu_and_cuda(self):
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            x = torch.randn(37, 11, device=device)
            centroids = torch.randn(7, 11, device=device)
            expected = (x[:, None, :] - centroids[None, :, :]).square().sum(-1).argmin(-1)
            for chunk_size in (1, 8, 1024):
                with self.subTest(device=device, chunk_size=chunk_size):
                    actual = nearest_centroid_indices(x, centroids, chunk_size)
                    self.assertTrue(torch.equal(actual, expected))

    def test_ties_choose_first_centroid_and_empty_input_is_supported(self):
        centers = torch.tensor([[0., 0.], [0., 0.], [2., 0.]])
        actual = nearest_centroid_indices(torch.tensor([[0., 0.], [1., 0.], [2., 0.]]), centers, 1)
        self.assertEqual(actual.tolist(), [0, 0, 2])
        self.assertEqual(tuple(nearest_centroid_indices(torch.empty(0, 2), centers).shape), (0,))

    def test_centroid_means_match_original_update(self):
        x = torch.tensor([[0., 0.], [0., 2.], [8., 0.], [8., 2.], [20., 0.], [20., 2.]])
        centers = x[[0, 2, 4]].clone()
        assignments = (x[:, None, :] - centers[None, :, :]).square().sum(-1).argmin(-1)
        expected = torch.stack([x[assignments == index].mean(0) for index in range(3)])
        model = Kmeans(k=3, chunk_size=2)
        model.centroids = centers
        model._update_centroids(x)
        self.assertTrue(torch.equal(model.assignment, assignments))
        torch.testing.assert_close(model.centroids, expected)

    def test_empty_cluster_is_reseeded_from_input(self):
        x = torch.tensor([[0., 0.], [2., 0.], [4., 0.]])
        model = Kmeans(k=2, chunk_size=1)
        model.centroids = torch.zeros(2, 2)
        model._update_centroids(x)
        torch.testing.assert_close(model.centroids[0], x.mean(0))
        self.assertTrue(any(torch.equal(model.centroids[1], row) for row in x))

    def test_kmeans_converges_without_an_autograd_graph(self):
        x = torch.tensor([[0., 0.], [0., 2.], [8., 0.], [8., 2.]], requires_grad=True)
        model = Kmeans(k=2, chunk_size=1)
        output = model.run(x)
        self.assertFalse(output.centroids.requires_grad)
        self.assertTrue(torch.isfinite(output.centroids).all())
        torch.testing.assert_close(output.centroids.sort(dim=0).values, torch.tensor([[0., 1.], [8., 1.]]))

    def test_invalid_chunks_and_too_few_samples_are_reported(self):
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "positive integer"):
                Kmeans(k=2, chunk_size=size)
        with self.assertRaisesRegex(ValueError, "at least 8 input vectors"):
            Kmeans(k=8).run(torch.randn(4, 3))

    def test_distance_blocks_respect_chunk_limit(self):
        with patch.object(torch, "addmm", wraps=torch.addmm) as multiply:
            nearest_centroid_indices(torch.randn(19, 5), torch.randn(7, 5), chunk_size=4)
        self.assertEqual(multiply.call_count, 5)
        self.assertEqual([call.args[1].shape[0] for call in multiply.call_args_list], [4, 4, 4, 4, 3])

    def test_vq_values_and_gradients_match_unchunked_reference(self):
        quantizer = VectorQuantizer(8, 4, distance_chunk_size=2)
        x = torch.randn(6, 4, requires_grad=True)
        mask = torch.tensor([False, True, False, False, True, False])
        ref_x = x.detach().clone().requires_grad_()
        ref_weights = quantizer.embeddings.weight.detach().clone().requires_grad_()
        valid = ref_x[~mask]
        ids = (valid[:, None, :] - ref_weights[None, :, :]).square().sum(-1).argmin(-1)
        chosen = ref_weights[ids]
        ref_loss = (torch.nn.functional.mse_loss(chosen, valid.detach()) +
                    quantizer.commitment_cost * torch.nn.functional.mse_loss(chosen.detach(), valid))
        ref_output = torch.zeros_like(ref_x)
        ref_output[~mask] = valid + (chosen - valid).detach()

        output, loss, actual_ids = quantizer(x, mask)
        torch.testing.assert_close(output, ref_output)
        torch.testing.assert_close(loss, ref_loss)
        self.assertTrue(torch.equal(actual_ids[~mask], ids))
        self.assertTrue(torch.all(actual_ids[mask] == -1))
        (loss + output.square().sum()).backward()
        (ref_loss + ref_output.square().sum()).backward()
        torch.testing.assert_close(x.grad, ref_x.grad)
        torch.testing.assert_close(quantizer.embeddings.weight.grad, ref_weights.grad)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_reported_12000_by_4096_by_64_initialization_fits_small_cuda_workspace(self):
        # Reproduce the exact dimensions that used to need an 11.72 GiB
        # broadcast tensor, including all three residual layers and VQ lookup.
        quantizer = Quantize__share([4096] * 4, 3, 64, distance_chunk_size=1024).cuda()
        features = torch.randn(3000, 4, 64, device="cuda")
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        quantizer.vq_init(features)
        torch.cuda.synchronize()
        additional_peak = torch.cuda.max_memory_allocated() - baseline
        self.assertLess(additional_peak, 256 * 1024 ** 2)
        for layer in quantizer.rqs.vq_layers:
            self.assertTrue(torch.isfinite(layer.embeddings.weight).all())


if __name__ == "__main__":
    unittest.main()
