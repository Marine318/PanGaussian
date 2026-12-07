import math
from collections import defaultdict
from functools import lru_cache
from tempfile import TemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .sampled import sampled_features


def field_initialization(n, dims, membership, previous, rng):
    proto = F.normalize(
        torch.randn((membership.shape[0], dims), device="cuda", generator=rng)
    )
    # Each distinct covering instance contributes once, regardless of its view count.
    data = (
        F.normalize(torch.randn((n, dims), device="cuda", generator=rng))
        if previous is None
        else previous.to(device="cuda", copy=True)
    )
    if previous is None:
        total = torch.zeros_like(data)
        for c in range(len(proto)):
            ids = membership.indices[membership.indptr[c] : membership.indptr[c + 1]]
            total[torch.as_tensor(ids.astype(np.int64), device="cuda")] += proto[c]
        for start in range(0, n, 65536):
            dst = data[start : start + 65536]
            sums = total[start : start + 65536]
            covered = sums.norm(dim=1) > 0
            dst[covered] = F.normalize(sums[covered])
    else:
        # Preserve the parent field. Close-by child prototypes provide distinct anchors.
        for c in range(len(proto)):
            ids = membership.indices[membership.indptr[c] : membership.indptr[c + 1]]
            ids = torch.as_tensor(
                ids[:: max(1, len(ids) // 4096)].astype(np.int64), device="cuda"
            )
            if len(ids):
                proto[c] = F.normalize((data[ids].mean(0) + 0.5 * proto[c])[None])[0]
    return torch.nn.Parameter(data), proto


def balanced_proto_loss(feat, labels):
    _, inv, nums = torch.unique(labels, return_inverse=True, return_counts=True)
    means = (
        feat.new_zeros((len(nums), feat.shape[1])).index_add_(0, inv, feat)
        / nums[:, None]
    )
    spread = feat.new_zeros(len(nums)).index_add_(
        0, inv, (feat - means[inv]).norm(dim=1)
    )
    temperature = (
        (10 * spread / (nums * torch.log(nums + 1000.0))).clamp(0.5, 1.0).detach()
    )
    ce = F.cross_entropy(feat @ means.T / temperature, inv, reduction="none")
    return (ce / nums[inv]).sum() / len(nums)


def optimize(
    scene,
    views,
    rows,
    ids,
    labels,
    membership,
    steps,
    batch,
    lr,
    seed,
    previous=None,
    views_per_step=2,
    scratch=None,
    sampler=None,
    fused_adam=False,
    balanced_pixels=False,
    squared_anchor=False,
):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    random = np.random.default_rng(seed)
    field, proto = field_initialization(len(labels), 16, membership, previous, rng)
    opt = torch.optim.Adam([field], lr=lr, **({"fused": True} if fused_adam else {}))
    by_view = defaultdict(list)
    for j, row in enumerate(rows):
        by_view[row.view].append(j)
    # Interleaved int32 records allow gathering the sampled pixel and label
    # together. Only one dense image target is allocated while building the file.
    ranges = {}
    class_ranges = {}
    total = 0
    with TemporaryFile(dir=scratch) as backing:
        for i in sorted(by_view):
            view = views[i]
            target = np.full(view.width * view.height, -1, np.int32)
            for j in sorted(by_view[i], key=lambda j: -len(rows[j].pixels)):
                target[rows[j].pixels] = ids[j]
            pix = np.flatnonzero(target >= 0).astype(np.int32)
            if balanced_pixels:
                pix = pix[np.argsort(target[pix], kind="stable")]
                _, starts, sizes = np.unique(
                    target[pix], return_index=True, return_counts=True
                )
                class_ranges[i] = (starts, sizes)
            np.stack((pix, target[pix]), axis=1).tofile(backing)
            ranges[i] = (total, len(pix))
            total += len(pix)
        if not total:
            raise ValueError("No usable image supervision")
        backing.flush()
        records = np.memmap(backing, mode="r", dtype=np.int32, shape=(total, 2))
    del by_view, target, pix
    valid = np.flatnonzero(labels >= 0).astype(np.int32)
    if not len(valid) or not ranges:
        raise ValueError("No usable graph supervision")
    covered = torch.as_tensor(valid, device="cuda")
    point_labels = torch.as_tensor(labels, device="cuda", dtype=torch.int32)
    # Mix uniform and class-balanced point samples so rare communities get updates.
    grouped = valid[np.argsort(labels[valid], kind="stable")]
    _, starts, sizes = np.unique(labels[grouped], return_counts=True, return_index=True)
    schedule = []
    log = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        normalized = F.normalize(field) if sampler is None else None
        rays = []
        feature_batches, label_batches = [], []
        for _ in range(min(views_per_step, len(ranges))):
            if not schedule:
                schedule = list(random.permutation(list(ranges)))
            i = schedule.pop()
            offset, count = ranges[i]
            sample = random.choice(
                count,
                size=min(max(1, batch // views_per_step), count),
                replace=False,
            )
            if balanced_pixels and len(sample) > 1:
                starts_view, sizes_view = class_ranges[i]
                # Keep half of the uniform draw and give small visible classes
                # equal probability in the other half of the pixel batch.
                k = len(sample) // 2
                classes_view = random.integers(len(starts_view), size=k)
                sample[:k] = starts_view[classes_view] + random.integers(
                    sizes_view[classes_view]
                )
            sampled = torch.as_tensor(
                records[offset + sample], device="cuda", dtype=torch.long
            )
            image_ids, image_labels = sampled.unbind(dim=1)
            if sampler is None:
                _, _, rendered = scene.render(views[i], normalized)
                feature_batches.append(F.normalize(rendered.flatten(1)[:, image_ids].T))
                del rendered
            else:
                rays.append(sampler.weights(views[i], image_ids))
            label_batches.append(image_labels)
        classes = random.integers(len(starts), size=batch // 2)
        by_class = grouped[
            starts[classes]
            + (random.random(len(classes)) * sizes[classes]).astype(np.int64)
        ]
        uniform = covered[
            torch.randint(
                len(covered), (batch - len(classes),), device="cuda", generator=rng
            )
        ]
        points = torch.cat([uniform, torch.as_tensor(by_class, device="cuda")])
        y = point_labels[points].long()
        if sampler is None:
            feat3 = normalized[points]
        else:
            feature_batches, feat3 = sampled_features(field, rays, points)
        loss2 = balanced_proto_loss(
            torch.cat(feature_batches), torch.cat(label_batches)
        )
        loss3 = balanced_proto_loss(feat3, y)
        _, inv, counts = y.unique(return_inverse=True, return_counts=True)
        residual = feat3 - proto[y]
        distance = (
            residual.square().sum(dim=1) if squared_anchor else residual.norm(dim=1)
        )
        anchor = (distance / counts[inv]).sum() / len(counts)
        weight = 0.5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
        loss = loss2 + loss3 + weight * anchor
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective at step {step}")
        loss.backward()
        opt.step()
        del normalized, feature_batches, feat3, rays
        if step in (0, steps - 1) or (step + 1) % 50 == 0:
            entry = {
                "step": step + 1,
                "rendered": float(loss2.detach()),
                "direct": float(loss3.detach()),
                "anchor": float(anchor.detach()),
                "anchor_weight": weight,
            }
            log.append(entry)
            print(entry, flush=True)
    opt.zero_grad(set_to_none=True)
    del opt
    return F.normalize(field.detach()), log


@lru_cache(maxsize=3)
def hdbscan_class(backend):
    if backend in ("auto", "cuml"):
        try:
            from cuml.cluster import HDBSCAN

            return HDBSCAN
        except ImportError:
            if backend == "cuml":
                raise
    elif backend != "cpu":
        raise ValueError(f"Unknown HDBSCAN backend {backend}")
    try:
        from hdbscan import HDBSCAN
    except ImportError:
        from sklearn.cluster import HDBSCAN
    return HDBSCAN


def cluster(
    xyz, features, voxel, limit, min_cluster, *, point_ids=None, backend="auto"
):
    if len(xyz) < min_cluster:
        return np.zeros(len(xyz), np.int32)
    origin = xyz.min(axis=0)
    while True:
        cells = np.floor((xyz - origin) / voxel).astype(np.int32)
        # Packed voxel keys permit one representative per occupied cell.
        span = cells.max(0).astype(np.int64) + 1
        keys = (cells[:, 0].astype(np.int64) * span[1] + cells[:, 1]) * span[2] + cells[
            :, 2
        ]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        first = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
        if np.count_nonzero(first) <= limit:
            idx = order[first]
            inv = np.empty(len(keys), np.int32)
            inv[order] = np.cumsum(first, dtype=np.int32) - 1
            break
        voxel *= 1.4
    del cells, keys, order, sorted_keys, first
    if len(idx) < min_cluster:
        return np.zeros(len(xyz), np.int32)
    estimator = hdbscan_class(backend)
    engine = estimator(
        min_cluster_size=min_cluster,
        min_samples=min(30, min_cluster - 1),
        cluster_selection_epsilon=0.1,
        allow_single_cluster=True,
        **(
            {"output_type": "numpy"} if estimator.__module__.startswith("cuml.") else {}
        ),
    )
    y = np.asarray(
        engine.fit_predict(features[idx if point_ids is None else point_ids[idx]]),
        dtype=np.int32,
    )
    ok = y >= 0
    if not ok.any():
        return np.full(len(xyz), -1, np.int32)
    if not ok.all():
        _, nn = cKDTree(xyz[idx[ok]]).query(xyz[idx[~ok]], workers=4)
        y[~ok] = y[ok][nn]
    return y[inv]
