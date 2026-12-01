import numpy as np
import torch

from numbers import Integral
from typing import NamedTuple


def validate_chunk_size(chunk_size):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
        raise ValueError("distance chunk size must be a positive integer")
    return int(chunk_size)


@torch.no_grad()
def nearest_centroid_indices(x: torch.Tensor, centroids: torch.Tensor, chunk_size=1024):
    """Squared Euclidean nearest neighbours with O(chunk_size * K) workspace.

    Never construct [N, K, D] broadcast differences or retain an [N, K]
    distance matrix. The discrete assignment needs no autograd graph.
    """
    chunk_size = validate_chunk_size(chunk_size)
    if x.ndim != 2 or centroids.ndim != 2 or x.shape[1] != centroids.shape[1]:
        raise ValueError("x and centroids must be matrices with the same feature dimension")
    if centroids.shape[0] == 0:
        raise ValueError("At least one centroid is required")
    indices = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    centroid_norms = centroids.square().sum(dim=1).unsqueeze(0)
    for start in range(0, x.shape[0], chunk_size):
        block = x[start:start + chunk_size]
        # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c
        distances = torch.addmm(centroid_norms, block, centroids.t(), beta=1, alpha=-2)
        distances.add_(block.square().sum(dim=1, keepdim=True))
        indices[start:start + block.shape[0]] = distances.argmin(dim=1)
        del distances
    return indices


def kmeans_init_(tensor: torch.Tensor, x: torch.Tensor, chunk_size=1024):
    assert tensor.dim() == 2
    assert x.dim() == 2

    with torch.no_grad():
        k, _ = tensor.shape
        kmeans_out = Kmeans(k=k, chunk_size=chunk_size).run(x)
        tensor.data.copy_(kmeans_out.centroids)


class KmeansOutput(NamedTuple):
    centroids: torch.Tensor
    assignment: torch.Tensor


class Kmeans:
    def __init__(self,
                 k: int,
                 max_iters: int = None,
                 stop_threshold: float = 1e-10,
                 chunk_size: int = 1024) -> None:
        self.k = k
        self.iters = max_iters
        self.stop_threshold = stop_threshold
        self.centroids = None
        self.assignment = None
        self.chunk_size = validate_chunk_size(chunk_size)

    def _init_centroids(self, x: torch.Tensor) -> None:
        B, D = x.shape
        if B < self.k:
            raise ValueError(f"K-means needs at least {self.k} input vectors, got {B}; reduce the codebook size")
        init_idx = np.random.choice(B, self.k, replace=False)
        self.centroids = x[init_idx, :]
        self.assignment = None

    @torch.no_grad()
    def _update_centroids(self, x):
        centroid_idx = nearest_centroid_indices(x, self.centroids, self.chunk_size)
        # Accumulate cluster sums directly, rather than making a [K, N] mask
        # and synchronizing the GPU once for every cluster.
        counts = torch.bincount(centroid_idx, minlength=self.k)
        sums = torch.zeros_like(self.centroids)
        sums.index_add_(0, centroid_idx, x)
        self.centroids.copy_(sums / counts.clamp_min(1).unsqueeze(1))
        empty_clusters = (counts == 0).nonzero(as_tuple=True)[0]
        if empty_clusters.numel():
            replacements = torch.randint(x.shape[0], (empty_clusters.numel(),), device=x.device)
            self.centroids[empty_clusters] = x[replacements]
        self.assignment = centroid_idx

    @torch.no_grad()
    def run(self, x):
        self._init_centroids(x)

        i = 0
        while self.iters is None or i < self.iters:
            old_c = self.centroids.clone()
            old_assignment = self.assignment
            self._update_centroids(x)
            # GPU reductions can differ slightly even after assignments stop
            # changing. Stable assignments already constitute Lloyd convergence.
            if ((old_assignment is not None and torch.equal(old_assignment, self.assignment)) or
                    torch.norm(self.centroids - old_c, dim=1).max() < self.stop_threshold):
                break
            i += 1

        return KmeansOutput(
            centroids=self.centroids,
            assignment=self.assignment
        )
