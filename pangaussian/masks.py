"""Mask NMS used by both CropFormer and grid-prompted SAM3."""

import cv2
import numpy as np


def distinct_masks(masks, threshold=0.8):
    """Keep the smaller region when two candidate masks have IoU above threshold."""
    areas = [np.count_nonzero(m) for m in masks]
    kept, boxes = [], []
    for i in np.argsort(areas, kind="stable"):
        area = areas[i]
        if not area:
            continue
        x, y, w, h = cv2.boundingRect(masks[i].astype(np.uint8))
        duplicate = False
        for j, (xx, yy, ww, hh) in reversed(list(zip(kept, boxes))):
            if areas[j] <= threshold * area:
                break
            xa, ya = max(x, xx), max(y, yy)
            xb, yb = min(x + w, xx + ww), min(y + h, yy + hh)
            required = threshold * (area + areas[j]) / (1 + threshold)
            if max(0, xb - xa) * max(0, yb - ya) <= required:
                continue
            overlap = np.count_nonzero(masks[i][ya:yb, xa:xb] & masks[j][ya:yb, xa:xb])
            if overlap > required:
                duplicate = True
                break
        if not duplicate:
            kept.append(int(i))
            boxes.append((x, y, w, h))
    return kept


def sparse_masks(path, height, width):
    """Stream the usual C-order NPZ, keeping only sorted foreground pixels."""
    from zipfile import ZipFile

    from numpy.lib import format as fmt

    pixels = []
    with ZipFile(path) as archive, archive.open("arr_0.npy") as member:
        version = fmt.read_magic(member)
        if version in ((1, 0), (2, 0)):
            header = (
                fmt.read_array_header_1_0
                if version == (1, 0)
                else fmt.read_array_header_2_0
            )
            shape, fortran, dtype = header(member)
            if len(shape) != 3 or shape[1:] != (height, width) or dtype.hasobject:
                raise ValueError(f"Invalid mask stack {path}: {shape}, {dtype}")
            if not fortran:
                size = height * width * dtype.itemsize
                for _ in range(shape[0]):
                    mask = np.frombuffer(
                        member.read(size), dtype=dtype, count=height * width
                    )
                    pixels.append(np.flatnonzero(mask).astype(np.int32))
                return sparse_nms(pixels, width)
    # Fortran-order stacks interleave different masks on disk.
    with np.load(path, allow_pickle=False) as data:
        masks = data["arr_0"]
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError(f"Mask size does not match camera: {path} {masks.shape}")
        pixels = [np.flatnonzero(mask).astype(np.int32) for mask in masks]
    return sparse_nms(pixels, width)


def sparse_nms(pixels, width, threshold=0.8):
    kept = []
    boxes = []
    for i in sorted(range(len(pixels)), key=lambda k: len(pixels[k])):
        pix = pixels[i]
        if not len(pix):
            continue
        cols = pix % width
        box = (cols.min(), pix[0] // width, cols.max() + 1, pix[-1] // width + 1)
        duplicate = False
        for j, other in zip(reversed(kept), reversed(boxes)):
            small = pixels[j]
            if len(small) <= threshold * len(pix):
                break
            need = threshold * (len(small) + len(pix)) / (1 + threshold)
            w = max(0, min(box[2], other[2]) - max(box[0], other[0]))
            h = max(0, min(box[3], other[3]) - max(box[1], other[1]))
            if int(w) * int(h) <= need:
                continue
            inds = np.searchsorted(pix, small).clip(max=len(pix) - 1)
            if np.count_nonzero(pix[inds] == small) > need:
                duplicate = True
                break
        if not duplicate:
            kept.append(i)
            boxes.append(box)
    return [(i, pixels[i]) for i in kept]
