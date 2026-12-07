"""Atomic, read-only mmap storage for projected Gaussian and pixel indices."""

import fcntl
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .graph import Mask


def mapped_projections(root, signature, build):
    # The schema version is part of the key so older layouts can coexist.
    digest = hashlib.sha256(
        json.dumps([1, signature], sort_keys=True).encode()
    ).hexdigest()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / digest
    with (root / (digest + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=root) as work:
                stage = Path(work) / "rows"
                stage.mkdir()
                index = []
                point_end = pixel_end = 0
                with (
                    (stage / "points.i32").open("wb") as points,
                    (stage / "pixels.i32").open("wb") as pixels,
                ):
                    for row in build():
                        row.points.astype("<i4", copy=False).tofile(points)
                        row.pixels.astype("<i4", copy=False).tofile(pixels)
                        point_end += len(row.points)
                        pixel_end += len(row.pixels)
                        index.append((row.view, row.index, point_end, pixel_end))
                np.save(
                    stage / "index.npy",
                    np.asarray(index, dtype=np.int64).reshape(-1, 4),
                )
                stage.rename(target)
        else:
            print(f"Reusing projected masks {digest[:12]}", flush=True)
    index = np.load(target / "index.npy", allow_pickle=False)
    if not len(index):
        return []
    points = np.memmap(target / "points.i32", dtype="<i4", mode="r")
    pixels = np.memmap(target / "pixels.i32", dtype="<i4", mode="r")
    if (len(points), len(pixels)) != tuple(index[-1, 2:]):
        raise ValueError(f"Incomplete projected mask cache in {target}")
    rows = []
    p = q = 0
    for view, mask, end, stop in index:
        rows.append(Mask(int(view), int(mask), points[p:end], pixels[q:stop]))
        p, q = end, stop
    return rows
