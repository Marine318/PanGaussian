"""Fit the neighborhood of a removed object to supplied repaired camera images."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData

from pangaussian.editor import EditorCloud
from pangaussian.scene_io import read_views


def refine(a):
    if a.output.exists():
        raise FileExistsError(f"Choose a new output file: {a.output}")
    cloud = EditorCloud(a.edited, require_features=False)
    region = PlyData.read(str(a.selection), mmap="r")["vertex"].data
    if not len(region):
        raise ValueError("The exported selection is empty")
    lower = torch.tensor([float(region[k].min()) for k in "xyz"], device="cuda")
    upper = torch.tensor([float(region[k].max()) for k in "xyz"], device="cuda")
    pad = (upper - lower).norm().clamp_min(1e-5) * a.padding
    xyz = cloud.get_xyz
    inside = ((xyz >= lower - pad) & (xyz <= upper + pad)).all(dim=1)
    # Keep the deleted object transparent while fitting its surroundings.
    ids = torch.where(inside & (cloud._opacity[:, 0].sigmoid() > 1 / 255))[0]
    if not len(ids):
        raise ValueError(
            "No visible Gaussian neighbors in this region; check the scene or increase --padding"
        )
    views = [(v, a.images / (v.name + ".png")) for v in read_views(a.scene)]
    views = [(v, f) for v, f in views if f.is_file()]
    if not views:
        raise ValueError("Supply repaired PNGs named for registered cameras")
    position = torch.nn.Parameter(xyz[ids].clone())
    color = torch.nn.Parameter(cloud.sh[ids, 0].clone())
    opacity = torch.nn.Parameter(cloud._opacity[ids].clone())
    optimizer = torch.optim.Adam(
        [
            {"params": [position], "lr": a.position_lr},
            {"params": [color, opacity], "lr": a.appearance_lr},
        ]
    )
    for step in range(a.steps):
        v, target = views[step % len(views)]
        with Image.open(target) as im:
            rgb = im.convert("RGB")
            if rgb.size != (v.width, v.height):
                rgb = rgb.resize((v.width, v.height), Image.Resampling.BILINEAR)
            pixels = (
                torch.from_numpy(np.array(rgb))
                .to("cuda", torch.float32)
                .permute(2, 0, 1)
                / 255
            )
        means = xyz.index_copy(0, ids, position)
        dc = cloud.sh[:, 0].index_copy(0, ids, color)
        sh = torch.cat((dc[:, None], cloud.sh[:, 1:]), dim=1)
        weights = cloud._opacity.index_copy(0, ids, opacity).sigmoid()
        cfg = v.raster.raster_settings._replace(sh_degree=cloud.degree)
        raster = type(v.raster)(cfg)
        rendered = raster(
            means3D=means,
            means2D=cloud.screen,
            shs=sh,
            opacities=weights,
            scales=cloud.scales,
            rotations=cloud.rotations,
        )[0]
        loss = F.l1_loss(rendered, pixels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite photometric loss during repair")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        xyz[ids] = position
        cloud.sh[ids, 0] = color
        cloud._opacity[ids] = opacity
    cloud.export(a.output)
    print(
        f"Saved {a.output} ({len(ids)} editable neighbors, {len(views)} repaired views)"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scene", "edited", "selection", "images", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--padding",
        type=float,
        default=0.1,
        help="margin as a fraction of the object's bounding-box diagonal",
    )
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--position-lr", type=float, default=0.0001)
    p.add_argument("--appearance-lr", type=float, default=0.0025)
    args = p.parse_args()
    if (
        args.steps < 1
        or args.padding < 0
        or min(args.position_lr, args.appearance_lr) <= 0
    ):
        p.error("steps and learning rates must be positive, and padding nonnegative")
    refine(args)
