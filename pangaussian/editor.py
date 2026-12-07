"""Read editable Gaussian fields, render a view and export the current scene."""

import os
from math import isqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization_wodilate import GaussianRasterizer
from plyfile import PlyData, PlyElement

from .scene_io import View, read_views


def hierarchy_levels(model):
    indices = set()
    for folder, leaf in (
        ("hierarchy_level", "features.npy"),
        ("point_cloud", "Final/point_cloud.ply"),
    ):
        for f in (Path(model) / folder).glob(f"level_*/{leaf}"):
            name = f.relative_to(Path(model) / folder).parts[0]
            if name[6:].isdigit():
                indices.add(int(name[6:]))
    return sorted(indices)


def load_level(scene, model, level):
    folder = Path(model) / f"hierarchy_level/level_{level}"
    field = folder / "features.npy"
    if field.is_file():
        cloud = EditorCloud(Path(scene) / "point_cloud.ply", field)
    else:
        cloud = EditorCloud(
            Path(model) / f"point_cloud/level_{level}/Final/point_cloud.ply"
        )
    labels = folder / "entity_labels.npy"
    if labels.is_file():
        labels = np.load(labels, mmap_mode="r", allow_pickle=False)
        if labels.shape != (len(cloud._xyz),) or labels.dtype.kind not in "iu":
            raise ValueError("The hierarchy labels do not match this Gaussian field")
        cloud.labels = labels
    return cloud


class EditorCloud:
    seg_feat_dim = 16

    def __init__(self, path, field=None, *, require_features=True):
        self.path = Path(path)
        self.vertices = PlyData.read(str(path), mmap="r")["vertex"].data
        self.labels = None
        names = self.vertices.dtype.names
        if "entity_id" in names:
            self.labels = self.vertices["entity_id"]
        if not len(self.vertices):
            raise ValueError("The Gaussian point cloud is empty")

        def columns(keys):
            return torch.from_numpy(
                np.stack([self.vertices[k] for k in keys], axis=1).astype(
                    "f4", copy=False
                )
            ).cuda()

        self._xyz = columns(("x", "y", "z"))
        self._opacity = columns(["opacity"])
        self._scaling = columns([f"scale_{i}" for i in range(3)])
        self.scales = self._scaling.exp()
        self.rotations = F.normalize(columns([f"rot_{i}" for i in range(4)]))
        dc = columns([f"f_dc_{i}" for i in range(3)])[:, None, :]
        rest = sorted(
            (k for k in names if k.startswith("f_rest_")), key=lambda k: int(k[7:])
        )
        if rest:
            coeffs = columns(rest).reshape(len(dc), 3, -1).transpose(1, 2)
            self.sh = torch.cat((dc, coeffs), dim=1)
        else:
            self.sh = dc
        self.degree = isqrt(self.sh.shape[1]) - 1
        if (self.degree + 1) ** 2 != self.sh.shape[1] or not 0 <= self.degree <= 3:
            raise ValueError("Expected spherical harmonics of degree 0 through 3")
        self.screen = torch.zeros_like(self._xyz)
        self._seg_feature = None
        if field is not None:
            a = np.load(field, mmap_mode="c", allow_pickle=False)
            if a.shape != (len(dc), 16):
                raise ValueError("Expected one 16-dimensional feature per Gaussian")
            self._seg_feature = torch.from_numpy(a).to(
                device="cuda", dtype=torch.float32
            )
        elif "segfeat_0" in names:
            self._seg_feature = columns([f"segfeat_{i}" for i in range(16)])
        elif require_features:
            raise ValueError(
                "The PLY has no semantic field. Open a trained model or a semantic PLY."
            )
        self.features = (
            None if self._seg_feature is None else F.normalize(self._seg_feature, dim=1)
        )

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_seg_feature(self):
        return self.features

    @torch.no_grad()
    def render(self, view, background):
        cfg = view.raster.raster_settings._replace(bg=background, sh_degree=self.degree)
        rgb, _, pid, weight, _, features = GaussianRasterizer(cfg)(
            means3D=self._xyz,
            means2D=self.screen,
            shs=self.sh,
            opacities=self._opacity.sigmoid(),
            scales=self.scales,
            rotations=self.rotations,
            extra_attrs=self.features,
        )
        return dict(
            render=rgb,
            point_id_pixel=pid,
            point_weight_pixel=weight,
            extra_attri=features,
        )

    def export(self, path, indices=None):
        """Save edited positions and visibility while preserving original vertex attributes."""
        path = Path(path)
        if path.resolve() == self.path.resolve():
            raise ValueError("Choose a new path for the edited PLY")
        order = None if indices is None else indices.detach().cpu().numpy().reshape(-1)
        count = len(self.vertices) if order is None else len(order)
        if not count:
            raise ValueError("Select a group of Gaussians first")
        base = [
            k
            for k in self.vertices.dtype.names
            if not k.startswith("segfeat_") and k != "entity_id"
        ]
        label_attr = [("entity_id", "i4")] if self.labels is not None else []
        semantic = (
            [f"segfeat_{i}" for i in range(16)] if self.features is not None else []
        )
        dtype = np.dtype(
            [(k, self.vertices.dtype[k]) for k in base]
            + label_attr
            + [(k, "f4") for k in semantic]
        ).newbyteorder("<")
        buf = np.empty(min(32768, count), dtype=dtype)
        descriptor = np.broadcast_to(buf[:1], (count,))
        header = PlyData(
            [PlyElement.describe(descriptor, "vertex")], byte_order="<"
        ).header
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            partial = Path(temp.name)
            try:
                temp.write((header + "\n").encode("ascii"))
                for start in range(0, count, len(buf)):
                    end = min(count, start + len(buf))
                    ix = slice(start, end) if order is None else order[start:end]
                    selected = self.vertices[ix]
                    batch = buf[: end - start]
                    for k in base:
                        batch[k] = selected[k]
                    if self.labels is not None:
                        batch["entity_id"] = self.labels[ix]
                    coords = self._xyz[ix].detach().cpu().numpy()
                    for i, axis in enumerate(("x", "y", "z")):
                        batch[axis] = coords[:, i]
                    dc = self.sh[ix, 0].detach().cpu().numpy()
                    for i in range(3):
                        batch[f"f_dc_{i}"] = dc[:, i]
                    batch["opacity"] = self._opacity[ix, 0].detach().cpu().numpy()
                    if semantic:
                        values = self._seg_feature[ix].detach().cpu().numpy()
                        for i, k in enumerate(semantic):
                            batch[k] = values[:, i]
                    batch.tofile(temp)
                temp.flush()
                # Publish without overwriting an existing user export.
                os.link(partial, path)
            finally:
                partial.unlink(missing_ok=True)
        return path


def drag_delta(view, center, dx, dy):
    cfg = view.raster.raster_settings
    vm = cfg.viewmatrix
    depth = center @ vm[:3, 2] + vm[3, 2]
    camera_offset = torch.stack(
        (
            depth * dx * 2 * cfg.tanfovx / view.width,
            depth * dy * 2 * cfg.tanfovy / view.height,
            depth * 0,
        )
    )
    return camera_offset @ vm[:3, :3].T


def canvas_views(scene):
    views = read_views(Path(scene))
    if not views:
        raise ValueError("No registered cameras")
    # Use a fixed texture size when different cameras have different image sizes.
    w, h = views[0].width, views[0].height
    return [
        View(
            v.name,
            w,
            h,
            GaussianRasterizer(
                v.raster.raster_settings._replace(image_width=w, image_height=h)
            ),
        )
        for v in views
    ]
