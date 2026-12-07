from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .cache import mapped_projections
from .graph import Mask
from .masks import sparse_masks


class Backprojector:
    def __init__(self, scene, radius, xyz=None, max_neighbors=10):
        self.scene = scene
        self.xyz = scene.xyz.cpu().numpy() if xyz is None else xyz
        self.tree = None
        self.radius = radius
        self.max_neighbors = max_neighbors

    def collect(self, views, folder, suffix, *, cache=None, signature=None):
        def build():
            if self.tree is None and self.radius > 0:
                self.tree = cKDTree(self.xyz)
            return self._project(views, folder, suffix)

        if cache is None:
            return list(build())
        return mapped_projections(cache, signature, build)

    @torch.no_grad()
    def _project(self, views, folder, suffix):
        count = 0
        for i, view in enumerate(views):
            src = Path(folder) / (view.name + suffix + ".npz")
            masks = sparse_masks(src, view.height, view.width)
            pid, weights, _ = self.scene.render(view)
            pid = torch.where(weights > 0, pid, -1).cpu().numpy().ravel()
            winners, inv = np.unique(pid, return_inverse=True)
            valid = winners >= 0
            if self.radius > 0:
                neighbours = np.full(
                    (len(winners), self.max_neighbors), len(self.xyz), np.int32
                )
                if valid.any():
                    _, neighbours[valid] = self.tree.query(
                        self.xyz[winners[valid]],
                        k=range(1, self.max_neighbors + 1),
                        distance_upper_bound=self.radius,
                        workers=4,
                    )
            for j, pixels in masks:
                keys = np.unique(inv[pixels])
                keys = keys[winners[keys] >= 0]
                seeds = winners[keys]
                if len(seeds) < 5:
                    continue
                points = seeds
                if self.radius > 0:
                    candidates = np.unique(neighbours[keys])
                    candidates = candidates[candidates < len(self.xyz)]
                    xyz = self.xyz[seeds]
                    local = self.xyz[candidates]
                    inside = ((local >= xyz.min(0)) & (local <= xyz.max(0))).all(1)
                    points = np.union1d(seeds, candidates[inside])
                count += 1
                yield Mask(i, j, points.astype(np.int32, copy=False), pixels)
            if i % 10 == 0 or i == len(views) - 1:
                print(
                    f"{suffix} projection {i + 1}/{len(views)}, {count} masks",
                    flush=True,
                )
