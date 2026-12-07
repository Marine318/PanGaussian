"""Transfer a foreground/background prompt to other registered camera views."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pangaussian.scene_io import FrozenScene, read_views


def scores(features, coords, positive, negative, decay):
    def similarity(f, x, anchors):
        af, ax = anchors
        return (f @ af.T).add_(1).mul_(torch.cdist(x, ax).mul_(-decay).exp_())

    size = max(1, 2_000_000 // max(len(positive[0]), len(negative[0])))
    blocks = []
    for f, x in zip(features.split(size), coords.split(size)):
        pos = torch.quantile(similarity(f, x, positive), 0.95, dim=1)
        neg = similarity(f, x, negative).amax(dim=1)
        blocks.append(pos - 0.15 * neg)
    return torch.cat(blocks)


def prompt(path, view):
    with Image.open(path) as image:
        if image.size != (view.width, view.height):
            raise ValueError(f"Prompt {path} must match the reference image dimensions")
        return torch.from_numpy(np.asarray(image.convert("L")) > 128).cuda().flatten()


@torch.inference_mode()
def run(a):
    views = {v.name: v for v in read_views(a.scene)}
    reference = views[a.reference]
    selected = [views[n] for n in a.views] if a.views else list(views.values())
    if any(Path(v.name).is_absolute() or ".." in Path(v.name).parts for v in selected):
        raise ValueError("Camera names must be relative image paths")
    scene = FrozenScene(a.scene / "point_cloud.ply", stream_vertices=True)
    raw = np.load(
        a.model / f"hierarchy_level/level_{a.level}/features.npy",
        mmap_mode="c",
        allow_pickle=False,
    )
    if raw.shape != (len(scene.xyz), 16):
        raise ValueError("Expected a 16-dimensional feature for each Gaussian")
    field = F.normalize(
        torch.from_numpy(raw).to(device="cuda", dtype=torch.float32), dim=1
    )

    def render(v):
        features, xyz = scene.render_surface(v, field)
        return F.normalize(features.flatten(1).T, dim=1), xyz.reshape(-1, 3)

    f, x = render(reference)
    pos, neg = prompt(a.positive, reference), prompt(a.negative, reference)
    overlap = pos & neg
    groups = []
    for marked in (pos & ~overlap, neg & ~overlap):
        ids = torch.where(marked)[0]
        if not len(ids):
            raise ValueError("Provide distinct foreground and background marks")
        if a.max_anchors and len(ids) > a.max_anchors:
            ids = ids[:: (len(ids) + a.max_anchors - 1) // a.max_anchors]
        groups.append((f[ids], x[ids]))
    medians = [
        torch.quantile(scores(gf, gx, *groups, a.decay), 0.5) for gf, gx in groups
    ]
    threshold = (medians[0] + medians[1]) / 2
    del f, x
    for view in selected:
        features, xyz = render(view)
        mask = scores(features, xyz, *groups, a.decay) > threshold
        dest = a.output / (view.name + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(
            mask.view(view.height, view.width).byte().mul_(255).cpu().numpy()
        ).save(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scene", "model", "positive", "negative", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--reference",
        required=True,
        help="reference camera name without its file extension",
    )
    p.add_argument(
        "--views",
        nargs="+",
        help="output camera names (default: all registered cameras)",
    )
    p.add_argument("--level", type=int, default=0)
    p.add_argument(
        "--decay", type=float, default=0.5, help="spatial decay per scene unit"
    )
    p.add_argument(
        "--max-anchors",
        type=int,
        default=0,
        help="optional cap per prompt; 0 uses all marked pixels",
    )
    args = p.parse_args()
    if args.max_anchors < 0 or args.decay < 0 or args.level < 0:
        p.error("anchor count, decay and level must be nonnegative")
    run(args)
