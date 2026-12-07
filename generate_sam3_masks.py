"""Generate hierarchy candidates by prompting SAM3 on an automatic point grid."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from pangaussian.masks import distinct_masks
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
from utils import read_write_model as colmap


@torch.inference_mode()
def generate(model, processor, image, grid, threshold):
    state = processor.set_image(image)
    w, h = image.size
    axis = (np.arange(grid) + 0.5) / grid
    points = np.stack(np.meshgrid(axis * w, axis * h), axis=-1).reshape(-1, 1, 2)
    candidates = []
    for batch in np.array_split(points, (len(points) + 15) // 16):
        masks, scores, _ = model.predict_inst(
            state,
            point_coords=batch,
            point_labels=np.ones(batch.shape[:2], np.int32),
            multimask_output=True,
        )
        for mask in masks.reshape(-1, h, w)[scores.ravel() >= threshold]:
            binary = mask > 0
            if binary.sum() >= 16:
                candidates.append(binary)
    keep = distinct_masks(candidates)
    return (
        np.stack([candidates[i] for i in keep]) if keep else np.zeros((0, h, w), bool)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--score", type=float, default=0.80)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if min(args.grid, args.stride) < 1:
        parser.error("grid and stride must be positive")
    model = build_sam3_image_model(
        checkpoint_path=args.checkpoint, enable_inst_interactivity=True
    )
    processor = Sam3Processor(model)
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.scene / "images"
    sparse = args.scene / "sparse" / "0"
    if (sparse / "images.bin").is_file():
        poses = colmap.read_images_binary(sparse / "images.bin", read_points=False)
    else:
        poses = colmap.read_images_text(sparse / "images.txt", read_points=False)
    images = [image_dir / pose.name for pose in poses.values()]
    images.sort(
        key=lambda p: [
            int(s) if s.isdigit() else s
            for s in re.split(r"(\d+)", str(p.relative_to(image_dir)))
        ]
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for path in images[:: args.stride]:
            rel = path.relative_to(image_dir)
            dest = args.output / rel.parent / (path.stem + "_sam3.npz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue
            with Image.open(path) as image:
                masks = generate(
                    model, processor, image.convert("RGB"), args.grid, args.score
                )
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, masks)
            tmp.replace(dest)
            print(path.name, len(masks), flush=True)
