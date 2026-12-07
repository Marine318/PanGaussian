"""Inspect the nested partition across views or select one 3D cluster by clicking a rendered Gaussian."""

import argparse
from pathlib import Path

import numpy as np
import torch
from pangaussian.scene_io import FrozenScene, read_views
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement


@torch.no_grad()
def run(args):
    scene = FrozenScene(args.scene / "point_cloud.ply")
    views = {v.name: v for v in read_views(args.scene)}
    levels = sorted(
        (args.model / "hierarchy_level").glob("level_*/entity_labels.npy"),
        key=lambda p: int(p.parent.name.split("_")[-1]),
    )
    if not levels:
        raise FileNotFoundError("No completed hierarchy labels")
    labels = [np.load(p, mmap_mode="r") for p in levels]
    if any(len(y) != len(scene.xyz) for y in labels):
        raise ValueError("Scene geometry and label dimensions differ")
    selected = None
    if args.click:
        v = views[args.click[0]]
        x, y, level = map(int, args.click[1:])
        if not (0 <= x < v.width and 0 <= y < v.height and 0 <= level < len(labels)):
            raise ValueError("Click or level is outside the scene")
        pid, weight, _ = scene.render(v)
        gid = int(pid[y, x])
        if gid < 0 or weight[y, x] <= 0 or labels[level][gid] < 0:
            raise ValueError("No segmented Gaussian at the chosen pixel")
        selected = (level, labels[level][gid])
        if args.extract:
            keep = labels[level] == selected[1]
            args.extract.parent.mkdir(parents=True, exist_ok=True)
            PlyData(
                [PlyElement.describe(scene.vertices[keep], "vertex")], text=False
            ).write(str(args.extract))
    elif args.extract:
        raise ValueError("An extraction requires --click VIEW X Y LEVEL")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(666)
    palettes = [
        rng.integers(45, 245, (max(1, int(l.max()) + 1), 3), dtype=np.uint8)
        for l in labels
    ]
    for name in args.views:
        v = views[name]
        path = next(
            p
            for p in (args.scene / "images" / Path(name).parent).iterdir()
            if p.stem == Path(name).name
        )
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        pid, weight, _ = scene.render(v)
        ids = pid.cpu().numpy()
        ok = (weight.cpu().numpy() > 0) & (ids >= 0)
        cards = [("RGB", rgb)]
        for level, lab in enumerate(labels):
            values = lab[ids.clip(min=0)]
            covered = ok & (values >= 0)
            colored = rgb.copy()
            colors = palettes[level][values[covered]]
            colored[covered] = (0.20 * rgb[covered] + 0.80 * colors).astype(np.uint8)
            cards.append((f"Level {level}", colored))
        if selected:
            l, c = selected
            mask = ok & (labels[l][ids.clip(min=0)] == c)
            preview = (rgb * 0.25).astype(np.uint8)
            preview[mask] = rgb[mask]
            cards.append(("Selection", preview))
        thumb_width = min(400, v.width)
        height = round(v.height * thumb_width / v.width)
        panel = Image.new("RGB", (len(cards) * thumb_width, height + 25), "white")
        draw = ImageDraw.Draw(panel)
        for k, (label, pixels) in enumerate(cards):
            panel.paste(
                Image.fromarray(pixels).resize(
                    (thumb_width, height), Image.Resampling.LANCZOS
                ),
                (k * thumb_width, 25),
            )
            draw.text((k * thumb_width + 7, 5), label, fill="black")
        dest = args.output / (name + ".jpg")
        dest.parent.mkdir(parents=True, exist_ok=True)
        panel.save(dest, quality=92)
        print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--click", nargs=4, metavar=("VIEW", "X", "Y", "LEVEL"))
    p.add_argument(
        "--extract", type=Path, help="export all selected 3D Gaussian vertices as a PLY"
    )
    run(p.parse_args())
