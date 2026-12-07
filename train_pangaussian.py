"""Train PanGaussian on a frozen COLMAP 3DGS scene. Each completed level is restartable."""

import argparse
import fcntl
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import torch
from diff_gaussian_rasterization_wodilate import _C
from pangaussian.field import cluster, optimize
from pangaussian.graph import aligned_parts, associate, associate_parts
from pangaussian.project import Backprojector
from pangaussian.sampled import FrozenViews
from pangaussian.scene_io import FrozenScene, read_views
from scipy import sparse


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def save_supervision(folder, views, rows, ids, labels, matrix):
    np.save(folder / "graph_gaussian_ids.npy", labels)
    sparse.save_npz(folder / "prototype_membership.npz", matrix.astype(bool))
    by_view = defaultdict(list)
    for row, label in zip(rows, ids):
        by_view[views[row.view].name].append([int(row.index), int(label)])
    write_json(folder / "mask_ids.json", by_view)


def input_stamp(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def train(a):
    a.output.mkdir(parents=True, exist_ok=True)
    skip = set(a.exclude_views.read_text().splitlines()) if a.exclude_views else set()
    views = read_views(a.scene, a.stride, skip)
    if not views:
        raise ValueError("No training cameras")
    candidates = projector = scene = previous_folder = None
    scene_path = a.scene / "point_cloud.ply"
    for level in range(a.levels):
        level_started = time.monotonic()
        folder = a.output / "hierarchy_level" / f"level_{level}"
        folder.mkdir(parents=True, exist_ok=True)
        candidate_dir = a.candidates or a.scene / "sam"
        source = a.scene / "sam" if level == 0 else candidate_dir
        suffix = "_e" if level == 0 else a.candidate_suffix
        key = {
            "scene": input_stamp(scene_path),
            "seed": a.seed,
            "steps": a.steps,
            "batch": a.batch,
            "radius": a.radius,
            "resolution": a.resolution,
            "lr": a.lr,
            "views_per_step": a.views_per_step,
            "voxel": a.voxel,
            "limit": a.cluster_limit,
            "min_cluster": a.min_cluster,
            "stride": a.stride,
            "ply": a.write_ply,
            "masks": [input_stamp(source / (v.name + suffix + ".npz")) for v in views],
            "camera_model": [
                input_stamp(p)
                for p in sorted((a.scene / "sparse/0").glob("*"))
                if p.stem in ("cameras", "images")
            ],
        }
        if level >= 2:
            key["retain_hierarchy_context"] = True
        if a.reciprocal:
            key["reciprocal"] = True
        if a.balanced_pixels:
            key["balanced_pixels"] = True
        if a.squared_anchor:
            key["squared_anchor"] = True
        if a.ball_neighbors != 10:
            key["ball_neighbors"] = a.ball_neighbors
        if a.fused_adam:
            key["fused_adam"] = True
        if a.cluster_backend != "auto":
            key["cluster_backend"] = a.cluster_backend
        marker = folder / "complete.json"
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["inputs"] != key:
                raise ValueError(
                    f"Different inputs or settings in {folder}. Choose a fresh output."
                )
            if meta.get("stop"):
                break
            previous_folder = folder
            continue
        if scene is None:
            scene = FrozenScene(scene_path, stream_vertices=True)
            xyz = scene.xyz.cpu().numpy()
            n = len(xyz)
            projector = Backprojector(
                scene, a.radius, xyz, max_neighbors=a.ball_neighbors
            )
            has_sampled = hasattr(_C, "sampled_weights")
            if a.renderer == "sampled" and not has_sampled:
                raise RuntimeError(
                    "Rebuild the bundled CUDA rasterizer to enable sampled rendering"
                )
            sampler = (
                FrozenViews(
                    scene,
                    a.scratch,
                    a.view_cache_mb * (1 << 20),
                    storage=a.view_storage,
                )
                if has_sampled and a.renderer != "full"
                else None
            )
            print(
                "Training renderer:",
                "sampled" if sampler is not None else "full",
                flush=True,
            )
        signature = {
            "scene": key["scene"],
            "masks": key["masks"],
            "cameras": key["camera_model"],
            "views": [(v.name, v.width, v.height) for v in views],
            "radius": a.radius,
            "renderer": input_stamp(Path(_C.__file__)),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(),
        }
        if a.ball_neighbors != 10:
            signature["ball_neighbors"] = a.ball_neighbors
        parents = (
            np.load(previous_folder / "entity_labels.npy", mmap_mode="r")
            if previous_folder
            else None
        )
        part_groups = {}
        if level == 0:
            rows = projector.collect(
                views, source, suffix, cache=a.cache_dir, signature=signature
            )
            raw = len(rows)
            rows, ids, labels, membership = associate(
                rows, n, a.resolution, a.seed, a.reciprocal
            )
        else:
            if candidates is None:
                candidates = projector.collect(
                    views, source, suffix, cache=a.cache_dir, signature=signature
                )
            used = set()
            view_numbers = {v.name: i for i, v in enumerate(views)}
            for earlier in range(1, level):
                mapping = json.loads(
                    (folder.parent / f"level_{earlier}" / "mask_ids.json").read_text()
                )
                used.update(
                    (view_numbers[name], idx)
                    for name, pairs in mapping.items()
                    for idx, _ in pairs
                )
            part_groups = aligned_parts(candidates, parents, n, used)
            raw = sum(map(len, part_groups.values()))
            if not part_groups:
                write_json(marker, {"inputs": key, "stop": "no finer aligned masks"})
                print(
                    f"Stopping at level {level - 1}: no finer aligned masks", flush=True
                )
                break
            rows, ids, labels, membership = associate_parts(
                part_groups, n, a.resolution, a.seed, a.reciprocal
            )
        parent_ids = sorted(part_groups)
        del part_groups
        save_supervision(folder, views, rows, ids, labels, membership)
        stats = {
            "level": level,
            "views": len(views),
            "proposed": raw,
            "kept": len(rows),
            "graph_ids": membership.shape[0],
            "covered_fraction": float(np.mean(labels >= 0)),
        }
        print(stats, flush=True)
        previous = (
            torch.from_numpy(np.load(previous_folder / "features.npy", mmap_mode="c"))
            if previous_folder
            else None
        )
        field, history = optimize(
            scene,
            views,
            rows,
            ids,
            labels,
            membership,
            a.steps,
            a.batch,
            a.lr,
            a.seed + level,
            previous,
            a.views_per_step,
            scratch=a.scratch,
            sampler=sampler,
            fused_adam=a.fused_adam,
            balanced_pixels=a.balanced_pixels,
            squared_anchor=a.squared_anchor,
        )
        del rows, ids, labels, membership, previous
        # Bound the host transfer to one block, then cluster directly from the NPY file.
        feature_path = folder / "features.npy"
        tmp = folder / "features.tmp"
        output = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float32, shape=tuple(field.shape)
        )
        for start in range(0, n, 65536):
            output[start : start + 65536] = field[start : start + 65536].cpu().numpy()
        del output, field
        tmp.replace(feature_path)
        feat = np.load(feature_path, mmap_mode="r")
        if level == 0:
            partition = cluster(
                xyz,
                feat,
                a.voxel,
                a.cluster_limit,
                a.min_cluster,
                backend=a.cluster_backend,
            )
            if not np.any(partition >= 0):
                raise RuntimeError("All Level-0 representatives are HDBSCAN noise")
        else:
            partition = parents.copy()
            next_id = parents.max() + 1
            order = np.argsort(parents, kind="stable")
            sorted_parents = parents[order]
            for par in parent_ids:
                lo, hi = np.searchsorted(sorted_parents, [par, par + 1])
                idx = order[lo:hi]
                sub = cluster(
                    xyz[idx],
                    feat,
                    a.voxel,
                    a.cluster_limit,
                    a.min_cluster,
                    point_ids=idx,
                    backend=a.cluster_backend,
                )
                children = np.unique(sub[sub >= 0])
                if len(children) > 1:
                    partition[idx] = next_id + np.searchsorted(children, sub)
                    next_id += len(children)
            del order, sorted_parents
            valid = partition >= 0
            partition[valid] = np.unique(partition[valid], return_inverse=True)[1]
        np.save(folder / "entity_labels.npy", partition)
        if a.write_ply:
            scene.write_features(
                a.output
                / "point_cloud"
                / f"level_{level}"
                / "Final"
                / "point_cloud.ply",
                feat,
            )
        stats.update(
            clusters=len(np.unique(partition[partition >= 0])),
            seconds=round(time.monotonic() - level_started, 2),
            optimizer=history,
            renderer="sampled" if sampler is not None else "full",
            view_storage=a.view_storage if sampler else None,
            cluster_backend_requested=a.cluster_backend,
        )
        write_json(marker, {"inputs": key, "stats": stats})
        print(f"Level {level} complete: {stats['clusters']} clusters", flush=True)
        previous_folder = folder
        del feat, partition, parents


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-s", "--scene", required=True, type=Path)
    p.add_argument("-m", "--output", required=True, type=Path)
    p.add_argument(
        "--candidates", type=Path, help="directory containing hierarchy mask NPZs"
    )
    p.add_argument(
        "--candidate-suffix", default="_sam3", help="use _nms to reuse legacy SAM masks"
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        help="reuse disk-backed mask projections across runs (default: temporary)",
    )
    p.add_argument(
        "--scratch",
        type=Path,
        help="local scratch directory for temporary mmap files (default: system temporary directory)",
    )
    p.add_argument(
        "--renderer",
        choices=("auto", "full", "sampled"),
        default="auto",
        help="auto uses sampled rendering when the extension supports it",
    )
    p.add_argument(
        "--view-cache-mb",
        type=int,
        default=128,
        help="MiB of frozen camera data retained on GPU; 0 streams from scratch",
    )
    p.add_argument(
        "--view-storage",
        choices=("disk", "recompute"),
        default="disk",
        help="store projected cameras on scratch or recompute evicted cameras on GPU",
    )
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--steps", type=int, default=1000, help="optimizer steps per level")
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="keep every Nth camera in natural filename order",
    )
    p.add_argument(
        "--exclude-views", type=Path, help="text file with one camera stem per line"
    )
    p.add_argument("--views-per-step", type=int, default=2)
    p.add_argument(
        "--fused-adam",
        action="store_true",
        help="use the fused FP32 CUDA Adam kernel (PyTorch 2+)",
    )
    p.add_argument(
        "--balanced-pixels",
        action="store_true",
        help="sample half the 2D batch uniformly across visible graph IDs",
    )
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument(
        "--squared-anchor",
        action="store_true",
        help="use squared Euclidean distance in the prototype anchor loss",
    )
    p.add_argument("--lr", type=float, default=0.025)
    p.add_argument("--radius", type=float, default=0.03)
    p.add_argument(
        "--ball-neighbors",
        type=int,
        default=10,
        help="maximum neighbors per backprojected seed within the ball and mask bounds",
    )
    p.add_argument(
        "--reciprocal",
        action="store_true",
        help="retain mutual strongest matches per camera pair before Louvain",
    )
    p.add_argument("--resolution", type=float, default=1.0)
    p.add_argument("--voxel", type=float, default=0.01)
    p.add_argument("--cluster-limit", type=int, default=150000)
    p.add_argument(
        "--cluster-backend",
        choices=("auto", "cpu", "cuml"),
        default="auto",
        help="select the HDBSCAN implementation; auto prefers an importable cuML",
    )
    p.add_argument("--min-cluster", type=int, default=30)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--write-ply", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if (
        min(
            args.views_per_step,
            args.stride,
            args.steps,
            args.batch,
            args.ball_neighbors,
            args.levels,
            args.cluster_limit,
        )
        < 1
        or args.min_cluster < 2
        or args.view_cache_mb < 0
    ):
        p.error("invalid sampling, clustering or iteration count")
    if min(args.lr, args.voxel, args.resolution) <= 0 or args.radius < 0:
        p.error("invalid learning rate, voxel size, graph resolution or radius")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Training is already active in {args.output}")
        if args.scratch:
            args.scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=args.scratch, prefix="pangaussian-"
        ) as tmp:
            args.scratch = Path(tmp)
            args.cache_dir = args.cache_dir or args.scratch / "projections"
            train(args)
