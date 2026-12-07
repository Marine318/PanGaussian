# Copyright (c) Facebook, Inc. and its affiliates.
# Adapted from the Detectron2 and CropFormer inference examples.
"""Generate per-image entity mask stacks with an installed CropFormer checkout."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument(
        "--cropformer",
        type=Path,
        required=True,
        help="directory containing the mask2former package",
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--confidence", type=float, default=0.5)
    args = p.parse_args()
    sys.path.insert(0, str(args.cropformer.resolve()))
    from detectron2.config import get_cfg
    from detectron2.data.detection_utils import read_image
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    predictors = [
        args.cropformer / rel
        for rel in ("demo_cropformer/predictor.py", "predictor.py", "demo/predictor.py")
    ]
    source = next((f for f in predictors if f.is_file()), None)
    if source is None:
        p.error("CropFormer source directory must contain the inference predictor")
    spec = spec_from_file_location("cropformer_inference", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(args.config))
    cfg.MODEL.WEIGHTS = str(args.checkpoint.resolve())
    cfg.freeze()
    predictor = module.CropFormerPredictor(cfg)
    images = args.scene / "images"
    formats = Image.registered_extensions()
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in formats:
            continue
        relative = image.relative_to(images)
        dest = args.scene / "sam" / relative.parent / (image.stem + "_e.npz")
        if dest.is_file():
            continue
        pred = predictor(read_image(str(image), format="BGR"))["instances"]
        masks = pred.pred_masks[pred.scores >= args.confidence].cpu().numpy() > 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, masks[masks.sum((1, 2)).argsort()])
        tmp.replace(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
