"""Sample the original depth-sorted rays of a frozen 3DGS scene."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class FrozenViews:
    def __init__(self, scene, scratch, budget_bytes, *, storage="disk"):
        from diff_gaussian_rasterization_wodilate import _C

        if storage not in ("disk", "recompute"):
            raise ValueError(f"Unknown frozen-view storage mode: {storage}")
        self.storage = storage
        self.native = _C
        self.scene = scene
        self.scratch = Path(scratch)
        self.budget = budget_bytes
        self.resident = OrderedDict()
        self.bytes = 0
        self.saved = {}

    @torch.no_grad()
    def geometry(self, view):
        if view.name in self.resident:
            self.resident.move_to_end(view.name)
            return self.resident[view.name][0]
        if view.name not in self.saved:
            scene = self.scene
            s = view.raster.raster_settings
            arrays = self.native.prepare_frozen_view(
                scene.xyz,
                scene.colors,
                scene.opacity,
                scene.scales,
                scene.rotation,
                s.viewmatrix,
                s.projmatrix,
                s.campos,
                view.width,
                view.height,
                s.tanfovx,
                s.tanfovy,
            )
            size = sum(t.numel() * t.element_size() for t in arrays)
            if self.storage == "disk":
                path = self.scratch / f"frozen-{len(self.saved)}.bin"
                layout = []
                with path.open("wb") as stream:
                    for tensor in arrays:
                        # The CUDA traversal reads float2 and float4 vectors.
                        stream.write(bytes((-stream.tell()) % 16))
                        start = stream.tell()
                        tensor.cpu().numpy().tofile(stream)
                        layout.append(
                            (
                                start,
                                tuple(tensor.shape),
                                tensor.dtype,
                                tensor.numel() * tensor.element_size(),
                            )
                        )
                self.saved[view.name] = path, layout
                size = layout[-1][0] + layout[-1][-1]
        else:
            path, layout = self.saved[view.name]
            # Reload this camera with one contiguous host-to-device transfer.
            mapped = np.memmap(path, dtype=np.uint8, mode="c")
            packed = torch.from_numpy(mapped).to(self.scene.xyz.device)
            arrays = []
            for offset, shape, dtype, size in layout:
                arrays.append(packed[offset : offset + size].view(dtype).reshape(shape))
            size = layout[-1][0] + layout[-1][-1]
        if size <= self.budget:
            while self.bytes + size > self.budget:
                _, (_, old_size) = self.resident.popitem(last=False)
                self.bytes -= old_size
            self.resident[view.name] = (arrays, size)
            self.bytes += size
        return arrays

    def weights(self, view, pixels):
        return self.native.sampled_weights(
            pixels.to(torch.int32).contiguous(),
            view.width,
            view.height,
            *self.geometry(view),
        )


def sampled_features(field, rays, points):
    """Normalize each participating Gaussian once and alpha-compose sampled pixels."""
    all_ids = torch.cat([points] + [ids for ids, _, _ in rays])
    unique, inverse = torch.unique(all_ids, return_inverse=True)
    features = F.normalize(field[unique.long()])
    offset = len(points)
    direct = features[inverse[:offset]]
    rendered = []
    for ids, starts, weights in rays:
        local = inverse[offset : offset + len(ids)]
        rendered.append(
            F.normalize(
                F.embedding_bag(
                    local,
                    features,
                    starts,
                    mode="sum",
                    per_sample_weights=weights,
                    include_last_offset=True,
                )
            )
        )
        offset += len(ids)
    return rendered, direct
