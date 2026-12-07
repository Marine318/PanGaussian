# Copyright (C) 2024, OmniSeg3D: Omniversal 3D Segmentation via Hierarchical Contrastive Learning
# https://github.com/OceanYing/OmniSeg3D-GS
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting, and Gaussian-Grouping
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping

import math
import os
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import dearpygui.dearpygui as dpg
import matplotlib
import numpy as np
import torch
from diff_gaussian_rasterization_wodilate import GaussianRasterizer
from plyfile import PlyParseError
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.transform import Rotation as R
from pangaussian.editor import (
    EditorCloud,
    canvas_views,
    drag_delta,
    hierarchy_levels,
    load_level,
)
from pangaussian.scene_io import View
from pangaussian.edit_history import EditHistory
from pangaussian import studio_layout as layout
from utils.graphics_utils import (
    getWorld2View2,
    getProjectionMatrix,
    fov2focal,
    focal2fov,
)
from vis_utils.colormap_utils import vis_mask


def points_inside_convex_hull(
    point_cloud, mask, remove_outliers=True, outlier_factor=1
):
    """根据点云子集构造 3D 凸包，然后判断原始点云中哪些点落在该凸包内部。

    参数:
        point_cloud (torch.Tensor): 形状 (N, 3) 的点云坐标张量。
        mask (torch.Tensor): 形状 (N,) 的布尔张量，表示哪一部分点用于构造凸包。
        remove_outliers (bool): 是否在构造凸包前先去除子集中的异常点，默认 True。
        outlier_factor (float): IQR（四分位距）异常值系数，越大越“宽松”。

    返回:
        inside_hull_tensor_mask (torch.Tensor): 形状 (N,) 的布尔张量，True 表示该点在凸包内部。
    """

    # 根据 mask 从点云中选出子集点，并放到 CPU 转成 numpy，形状 (M, 3)
    masked_points = point_cloud[mask].cpu().numpy()
    if masked_points.shape[0] == 0:
        return torch.zeros(
            point_cloud.shape[0], dtype=torch.bool, device=point_cloud.device
        )

    # 可选：对子集点做异常值剔除，避免极端点破坏凸包形状
    if remove_outliers:
        Q1 = np.percentile(masked_points, 25, axis=0)
        Q3 = np.percentile(masked_points, 75, axis=0)
        IQR = Q3 - Q1

        outlier_mask = (masked_points < (Q1 - outlier_factor * IQR)) | (
            masked_points > (Q3 + outlier_factor * IQR)
        )
        filtered_masked_points = masked_points[~np.any(outlier_mask, axis=1)]
    else:
        filtered_masked_points = masked_points

    if filtered_masked_points.shape[0] < 4:
        # 点太少无法构建 3D Delaunay，直接返回原 mask
        inside_hull_tensor_mask = torch.zeros(
            point_cloud.shape[0], dtype=torch.bool, device=point_cloud.device
        )
        inside_hull_tensor_mask[mask] = True
        return inside_hull_tensor_mask

    # 使用过滤后的子集点构建 Delaunay 剖分，相当于定义一个 3D 凸包区域
    try:
        delaunay = Delaunay(filtered_masked_points)
    except QhullError:
        return mask.clone()

    # 对整个位点云中的每个点，判断是否在该 Delaunay 复合体（凸包）内部
    points_inside_hull_mask = delaunay.find_simplex(point_cloud.cpu().numpy()) >= 0

    # 将 numpy 布尔数组转为 GPU 上的 torch.Tensor
    inside_hull_tensor_mask = torch.tensor(
        points_inside_hull_mask, device=point_cloud.device
    )

    return inside_hull_tensor_mask


class CONFIG:
    r = 1  # scale ratio
    windows_size = 800
    window_width = int(windows_size / r)
    window_height = int(windows_size / r)

    width = int(windows_size / r)
    height = int(windows_size / r)

    radius = 2

    debug = False
    dt_gamma = 0.6

    # gaussian model
    sh_degree = 3

    convert_SHs_python = False
    compute_cov3D_python = False
    depth_ratio = 0.0

    white_background = True

    use_colmap_camera = True


class OrbitCamera:
    def __init__(self, W, H, r=2, fovy=60):
        self.W = W
        self.H = H
        self.radius = r  # camera distance from center
        self.center = np.array([0, 0, 0], dtype=np.float32)  # look at this point
        self.rot = R.from_quat(
            [0, 0, 0, 1]
        )  # init camera matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

        self.up = np.array([0, 1, 0], dtype=np.float32)  # need to be normalized!
        self.right = np.array([1, 0, 0], dtype=np.float32)  # need to be normalized!
        self.fovy = fovy
        self.translate = np.array([0, 0, self.radius])
        self.scale_f = 1.0

        self.rot_mode = 1  # rotation mode (1: self.pose_movecenter (movable rotation center), 0: self.pose_objcenter (fixed scene center))

    @property
    def pose_movecenter(self):
        # --- first move camera to radius : in world coordinate--- #
        res = np.eye(4, dtype=np.float32)
        res[2, 3] -= self.radius

        # --- rotate: Rc --- #
        rot = np.eye(4, dtype=np.float32)
        rot[:3, :3] = self.rot.as_matrix()
        res = rot @ res

        # --- translate: tc --- #
        res[:3, 3] -= self.center

        # --- Convention Transform --- #
        # now we have got matrix res=c2w=[Rc|tc], but gaussian-splatting requires convention as [Rc|-Rc.T@tc]
        res[:3, 3] = -rot[:3, :3].transpose() @ res[:3, 3]

        return res

    @property
    def pose_objcenter(self):
        res = np.eye(4, dtype=np.float32)

        # --- rotate: Rw --- #
        rot = np.eye(4, dtype=np.float32)
        rot[:3, :3] = self.rot.as_matrix()
        res = rot @ res

        # --- translate: tw --- #
        res[2, 3] += self.radius  # camera coordinate z-axis
        res[:3, 3] -= self.center  # camera coordinate x,y-axis

        # --- Convention Transform --- #
        # now we have got matrix res=w2c=[Rw|tw], but gaussian-splatting requires convention as [Rc|-Rc.T@tc]=[Rw.T|tw]
        res[:3, :3] = rot[:3, :3].transpose()

        return res

    @property
    def opt_pose(self):
        # --- deprecated ! Not intuitive implementation --- #
        res = np.eye(4, dtype=np.float32)

        res[:3, :3] = self.rot.as_matrix()

        scale_mat = np.eye(4)
        scale_mat[0, 0] = (
            self.scale_f
        )  # why apply scale ratio to rotation matrix? It's confusing.
        scale_mat[1, 1] = self.scale_f
        scale_mat[2, 2] = self.scale_f

        transl = self.translate - self.center
        transl_mat = np.eye(4)
        transl_mat[:3, 3] = transl

        return transl_mat @ scale_mat @ res

    # intrinsics
    @property
    def intrinsics(self):
        focal = self.H / (2 * np.tan(np.radians(self.fovy) / 2))
        return np.array([focal, focal, self.W // 2, self.H // 2])

    def orbit(self, dx, dy):
        if self.rot_mode == 1:  # rotate the camera axis, in world coordinate system
            up = self.rot.as_matrix()[:3, 1]
            side = self.rot.as_matrix()[:3, 0]
        elif self.rot_mode == 0:  # rotate in camera coordinate system
            up = -self.up
            side = -self.right
        rotvec_x = up * np.radians(0.01 * dx)
        rotvec_y = side * np.radians(0.01 * dy)

        self.rot = R.from_rotvec(rotvec_x) * R.from_rotvec(rotvec_y) * self.rot

    def scale(self, delta):
        # self.radius *= 1.1 ** (-delta)    # non-linear version
        self.radius -= 0.1 * delta  # linear version

    def pan(self, dx, dy, dz=0):
        if self.rot_mode == 1:
            # pan in camera coordinate system: project from [Coord_c] to [Coord_w]
            self.center += (
                0.0005 * self.rot.as_matrix()[:3, :3] @ np.array([dx, -dy, dz])
            )
        elif self.rot_mode == 0:
            # pan in world coordinate system: at [Coord_w]
            self.center += 0.0005 * np.array([-dx, dy, dz])


class GaussianSplattingGUI:
    def __init__(self, opt) -> None:
        self.opt = opt

        self.known_camera_mode = True
        self.train_cameras = canvas_views(opt.scene)
        width, height = self.train_cameras[0].width, self.train_cameras[0].height
        self.levels = hierarchy_levels(opt.output) if opt.output else []
        if not opt.ply and not self.levels:
            raise ValueError("Choose a trained hierarchy or supply a semantic PLY")
        self.cluster_level = self.levels[0] if self.levels else 0
        self.width = width  # opt.width
        self.height = height  # opt.height
        self.window_width = width
        self.window_height = height
        self.camera = OrbitCamera(width, height, r=opt.radius)

        bg_color = [1, 1, 1] if opt.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        self.bg_color = background
        self.render_buffer = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self.update_camera = True
        self.debug = opt.debug
        self.engine = self.read_cloud()

        # pure-Gaussian inpainted scene engine & mode flag
        self.inpaint_engine = None
        self.inpaint_mode_active = False

        self.proj_mat = None

        print("\nloading model file...")
        bounds = self.engine._xyz
        self.camera.center = -bounds.mean(dim=0).detach().cpu().numpy()
        self.camera.radius = max(
            0.01, float((bounds.amax(0) - bounds.amin(0)).norm()) * 0.6
        )

        self.do_pca()  # calculate self.proj_mat

        print("loading model file done.")

        dpg.create_context()
        dpg.configure_app(manual_callback_management=True)
        self.pick_entity = self.engine.labels is not None
        # --- for better operation --- #
        self.moving = False
        self.moving_middle = False
        self.mouse_pos = (0, 0)

        # --- for interactive segmentation --- #
        self.img_mode = 0
        self.clickmode_button = not self.pick_entity
        self.click_object_mode_button = False
        self.new_click = False
        self.prompt_num = 0
        self.new_click_xy = []
        self.click_instance_colors = []
        self.click_object_ids = []  # 对于 click_object_mode，每个点击对应一个固定的 object ID
        self.binary_threshold_button = False  # binary segmentation mode
        self.black_bg_button = False
        self.segment3d_flag = False
        # gaussian drag (move selected 3D gaussians by mouse dragging)
        self.drag_mode = False
        self.drag_group_ids = None
        self.drag_group_center = None
        self.drag_group_orig_xyz = None
        self.drag_active = False
        self.drag_start_xy = None
        self.current_camera = None
        self.drag_camera = None
        self.history = EditHistory()
        self.saved_export = None
        self.selection_mask = None
        self.selection_name = ""
        self.pending_action = None
        self.inspector_state = None
        # cluster / entity label modes
        self.cluster_mode = False
        self.cluster_label_features = None
        self.cluster_label_colors = None
        self.fusion_mode = False
        self.entity_label_mode = False
        self.entity_labels_tensor = None
        self.entity_label_colors = None
        self.label_to_proto_idx = None
        self.entity_labels_prev_tensor = None
        self.pc_view_active = False
        self.pc_view_state = "off"

        # cache for 2D click-based masks & point-to-pixel mapping (for segment3d in clickmode)
        self.last_click2d_mask = None  # 当前视图下的 2D 语义 mask（clickmode）
        self.current_pid = None

        # 对于每一次 clickmode 点击，记录该像素对应的 3D 高斯 id（用于跨视图的连通域种子约束）
        self.click_anchor_pids = []  # len == len(self.new_click_xy)

        # object classification head (trained at level_1)
        self.object_head = None
        self.object_head_loaded = False
        self.show_object_cls = False
        self.object_cls_colors = None

        # 尝试为当前层级加载分类头（仅 level_1 有效）
        self.load_object_head_if_exists()
        self.register_dpg()

    def get_model_path(self):
        return str(self.opt.output or self.opt.ply.parent)

    def read_cloud(self):
        if self.opt.ply:
            return EditorCloud(self.opt.ply)
        return load_level(self.opt.scene, self.opt.output, self.cluster_level)

    def set_cloud(self, cloud):
        self.engine = cloud
        self.do_pca()
        self.inpaint_mode_active = False
        self.pc_view_active = False
        self.pc_view_state = "off"
        self.cluster_label_features = self.cluster_label_colors = None
        self.entity_labels_tensor = self.entity_labels_prev_tensor = None
        self.entity_label_colors = self.label_to_proto_idx = None
        self.fusion_mode = self.cluster_mode = self.entity_label_mode = False
        self.show_object_cls = self.click_object_mode_button = False
        self.load_object_head_if_exists()
        dpg.configure_item("_overlay", items=self.overlays())
        dpg.set_value("_overlay", "None")
        available = self.selection_methods()
        dpg.configure_item("_method", items=available)
        self.choose_method(None, available[0])
        self.update_camera = True

    def selection_methods(self):
        methods = ["Entity"] if self.engine.labels is not None else []
        methods.append("Feature prompts")
        if self.object_head_loaded:
            methods.append("Object head")
        return methods

    def overlays(self):
        options = ["None"]
        if self.engine.labels is not None:
            options.extend(("Entity colors", "Cluster colors", "Fused labels"))
        if self.object_head_loaded:
            options.append("Object classes")
        return options

    def show_overlay(self, sender, value):
        self.entity_label_mode = value == "Entity colors"
        self.cluster_mode = value == "Cluster colors"
        self.fusion_mode = value == "Fused labels"
        self.show_object_cls = value == "Object classes"
        if self.entity_label_mode or self.cluster_mode or self.fusion_mode:
            self.init_cluster_prototypes()
        if value != "None":
            self.img_mode = 0
            dpg.set_value("_display", "RGB")
        self.update_camera = True

    def choose_method(self, sender, value):
        self.clear_prompts()
        self.pick_entity = value == "Entity"
        self.clickmode_button = value == "Feature prompts"
        self.click_object_mode_button = value == "Object head"
        if not self.pick_entity:
            self.show_overlay(None, "None")
            dpg.set_value("_overlay", "None")
        dpg.set_value("_method", value)
        self.update_camera = True

    def confirm_replace(self, action):
        if self.history.version == self.history.saved:
            action()
        else:
            self.pending_action = action
            dpg.show_item("_discard")

    def resolve_replace(self, discard):
        action, self.pending_action = self.pending_action, None
        dpg.hide_item("_discard")
        if discard and action:
            action()

    def open_ply(self, sender, data):
        path = Path(data["file_path_name"])
        self.confirm_replace(lambda: self.load_ply(path))

    def load_ply(self, path):
        try:
            cloud = EditorCloud(path)
        except (OSError, ValueError, KeyError, PlyParseError) as error:
            dpg.set_value("_edit_status", f"Could not open PLY: {error}")
            return
        self.opt.ply, self.opt.output = path, None
        self.opt.inpaint_ply = self.inpaint_engine = None
        self.levels = []
        self.cluster_level = 0
        self.history = EditHistory()
        self.saved_export = None
        self.set_cloud(cloud)
        dpg.configure_item("_toggle_repair", enabled=False)
        if dpg.does_item_exist("_level"):
            dpg.hide_item("_level")
        dpg.set_value("_scene_name", path.name)
        dpg.set_value("_edit_status", f"Opened {path.name}")

    def clear_prompts(self):
        self.new_click = self.segment3d_flag = False
        self.new_click_xy, self.click_instance_colors, self.click_object_ids = (
            [],
            [],
            [],
        )
        self.click_anchor_pids = []
        self.prompt_num = 0
        self.last_click2d_mask = self.current_pid = None
        self.drag_group_ids = self.drag_group_center = self.drag_group_orig_xyz = None
        self.drag_active = False
        self.selection_mask = None
        self.selection_name = ""
        self.update_camera = True

    def set_selection(self, ids, name):
        self.drag_group_ids = ids
        self.drag_group_orig_xyz = self.drag_group_center = None
        self.selection_name = name
        self.selection_mask = torch.zeros(
            len(self.engine._xyz), device=ids.device, dtype=torch.bool
        )
        self.selection_mask[ids] = True
        self.update_camera = True

    def no_match(self):
        self.drag_group_ids = self.selection_mask = None
        self.selection_name = ""
        dpg.set_value("_edit_status", "No match. Adjust similarity and select again.")

    @torch.no_grad()
    def remove_selection(self):
        ids = self.drag_group_ids
        if ids is None or self.inpaint_mode_active or self.pc_view_active:
            return
        self.history.record("remove", ids, self.engine._opacity[ids])
        self.engine._opacity[ids] = -16.0
        self.clear_prompts()
        dpg.set_value("_edit_status", f"Removed {len(ids):,} Gaussians")

    @torch.no_grad()
    def translate_selection(self):
        ids = self.drag_group_ids
        if (
            ids is None
            or self.pc_view_active
            or self.inpaint_mode_active
            or self.drag_active
        ):
            return
        offset = dpg.get_value("_offset")[:3]
        if not all(math.isfinite(v) for v in offset) or not any(offset):
            dpg.set_value("_edit_status", "Enter a finite, nonzero XYZ offset")
            return
        xyz = self.engine._xyz
        before = xyz[ids]
        updated = before + xyz.new_tensor(offset)
        if not torch.isfinite(updated).all():
            dpg.set_value("_edit_status", "Offset exceeds the scene coordinate range")
            return
        self.history.record("move", ids, before)
        xyz[ids] = updated
        dpg.set_value("_offset", [0.0, 0.0, 0.0])
        dpg.set_value("_edit_status", "Applied world-space offset")
        self.update_camera = True

    def undo_redo(self, redo=False):
        if self.inpaint_mode_active or self.pc_view_active or self.drag_active:
            return
        kind = self.history.step(self.engine, redo=redo)
        if kind is not None:
            self.clear_prompts()
            dpg.set_value("_edit_status", f"{'Redid' if redo else 'Undid'} {kind}")

    @torch.no_grad()
    def select_entity(self, x, y):
        if self.current_pid is None or self.engine.labels is None:
            return
        gid = int(self.current_pid[y, x])
        label = int(self.engine.labels[gid]) if gid >= 0 else -1
        if label < 0:
            self.clear_prompts()
            dpg.set_value("_edit_status", "No entity at this pixel")
            return
        ids = torch.from_numpy(np.flatnonzero(self.engine.labels == label)).cuda()
        self.set_selection(ids, f"Entity {label}")
        dpg.set_value("_edit_status", "")

    def save_edit(self, selection=False):
        ids = self.drag_group_ids if selection else None
        if selection and (ids is None or self.inpaint_mode_active):
            dpg.set_value("_edit_status", "Select an object before exporting it.")
            return
        name = "selection" if selection else "scene"
        path = self.opt.exports_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.ply"
        try:
            cloud = self.inpaint_engine if self.inpaint_mode_active else self.engine
            cloud.export(path, ids)
        except (OSError, ValueError) as error:
            dpg.set_value("_edit_status", str(error))
            return
        if not selection and not self.inpaint_mode_active:
            self.history.saved = self.history.version
            self.saved_export = path
        dpg.set_value("_edit_status", f"Saved {path.name}")
        print(f"Saved {path}", flush=True)

    @torch.no_grad()
    def init_cluster_prototypes(self):
        if self.cluster_label_features is not None:
            return
        labels = self.engine.labels
        if labels is None:
            self.cluster_mode = False
            return
        device = self.engine.get_seg_feature.device
        # 使用 long 类型以匹配后续像素标签张量的 dtype
        labels_tensor = (
            torch.from_numpy(np.array(labels, copy=True)).long().to(device).view(-1)
        )
        # 保存每个高斯的实体标签，用于 entity_label_mode
        self.entity_labels_tensor = labels_tensor

        feat = self.engine.get_seg_feature
        unique_labels = torch.unique(labels_tensor)
        # cluster_mode: prototype features per label
        label_features = torch.stack(
            [feat[labels_tensor == label].mean(0) for label in unique_labels]
        )
        label_features = label_features / (
            label_features.norm(dim=1, keepdim=True) + 1e-6
        )
        self.cluster_label_features = label_features
        self.cluster_label_colors = np.random.default_rng(666).random(
            (len(unique_labels), 3)
        )

        # label -> prototype index mapping (for fusion_mode)
        self.label_to_proto_idx = {}
        for idx, lab in enumerate(unique_labels.cpu().numpy()):
            self.label_to_proto_idx[int(lab)] = int(idx)

        # entity_label_mode: 构建按 label 值索引的颜色查找表
        valid_labs = unique_labels[unique_labels >= 0]
        if len(valid_labs) > 0:
            max_lab = int(valid_labs.max().item())
            colors = np.zeros((max_lab + 1, 3), dtype=np.float32)
            rand_colors = np.random.default_rng(666).random((len(valid_labs), 3))
            for i, lab in enumerate(valid_labs.cpu().numpy()):
                colors[lab] = rand_colors[i]
            self.entity_label_colors = colors

    @torch.no_grad()
    def init_prev_entity_labels(self):
        if self.opt.ply or self.entity_labels_prev_tensor is not None:
            return
        model_path = self.get_model_path()
        level = max(0, self.cluster_level - 1)
        labels_path = os.path.join(
            model_path, f"hierarchy_level/level_{level}", "entity_labels.npy"
        )
        if not os.path.exists(labels_path):
            print("prev entity_labels.npy not found:", labels_path)
            return
        labels = np.load(labels_path)
        device = self.engine.get_seg_feature.device
        labels_tensor = (
            torch.from_numpy(np.array(labels, copy=True)).long().to(device).view(-1)
        )
        self.entity_labels_prev_tensor = labels_tensor

    def load_object_head_if_exists(self):
        # 重置状态
        self.object_head = None
        self.object_head_loaded = False
        self.object_cls_colors = None

        # 目前分类头仅在 level_1 训练并保存
        if self.cluster_level == 1:
            head_filename = "object_head_level1.pth"
        elif self.cluster_level == 2:
            head_filename = "object_head_level2.pth"
        else:
            return

        if self.opt.ply or not self.opt.output:
            return
        ply_dir = self.opt.output / f"point_cloud/level_{self.cluster_level}/Final"
        head_path = os.path.join(ply_dir, head_filename)
        if not os.path.exists(head_path):
            print("[ObjectHead] not found:", head_path)
            return

        try:
            state_dict = torch.load(head_path, map_location="cuda", weights_only=True)
        except Exception as e:
            print("[ObjectHead] failed to load:", head_path, "error:", e)
            return

        if "weight" not in state_dict:
            print("[ObjectHead] invalid state dict (no 'weight'):", head_path)
            return

        weight = state_dict["weight"]  # [out_channels, in_channels, 1, 1]
        if weight.dim() != 4 or weight.shape[2] != 1 or weight.shape[3] != 1:
            print("[ObjectHead] unexpected weight shape:", tuple(weight.shape))
            return

        out_ch, in_ch, _, _ = weight.shape
        in_ch_expected = self.engine.seg_feat_dim
        if in_ch != in_ch_expected:
            print(
                f"[ObjectHead] in_channels mismatch: head={in_ch}, seg_feat_dim={in_ch_expected}"
            )
            return

        head = torch.nn.Conv2d(in_ch, out_ch, kernel_size=1).cuda()
        try:
            head.load_state_dict(state_dict)
        except Exception as e:
            print("[ObjectHead] load_state_dict failed:", e)
            return

        head.eval()
        self.object_head = head
        self.object_head_loaded = True

        # 为每个类别分配固定颜色（0 号为背景：黑色）
        colors = np.random.default_rng(666).random((out_ch, 3)).astype(np.float32)
        if out_ch > 0:
            colors[0] = 0.0
        self.object_cls_colors = colors

        print(f"[ObjectHead] loaded from {head_path}, num_classes={out_ch}")

    def register_dpg(self):
        ### register texture
        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(
                self.width,
                self.height,
                self.render_buffer,
                format=dpg.mvFormat_Float_rgb,
                tag="_texture",
            )

        with dpg.window(
            tag="_primary_window", no_scrollbar=True, no_scroll_with_mouse=True
        ):
            dpg.add_text("PanGaussian Studio", tag="_studio_title", pos=(16, 9))
            dpg.add_text("", tag="_canvas_info", color=layout.MUTED, pos=(17, 39))
            dpg.add_image("_texture", tag="_scene_image")
            with dpg.group(tag="_canvas_footer", horizontal=True):
                dpg.add_text("", tag="_canvas_mode", color=layout.ACCENT)
                dpg.add_text("", tag="_canvas_hint", color=layout.MUTED)
        dpg.set_primary_window("_primary_window", True)

        def binary_threshold_callback(sender):
            self.binary_threshold_button = dpg.get_value(sender)
            print("binary_threshold_button = ", self.binary_threshold_button)

        def black_bg_callback(sender):
            self.black_bg_button = dpg.get_value(sender)
            print("black_bg_button = ", self.black_bg_button)

        def select_from_prompts():
            if self.new_click_xy:
                if dpg.get_value("_overlay") != "None":
                    dpg.set_value("_overlay", "None")
                    self.show_overlay(None, "None")
                self.segment3d_flag = True
                self.update_camera = True

        @torch.no_grad()
        def callback_inpaint3d():
            # 切换到纯高斯 inpaint 场景（使用单独的 GaussianModel），保持当前相机视角
            if self.inpaint_engine is None:
                self.inpaint_engine = EditorCloud(
                    self.opt.inpaint_ply, require_features=False
                )
            self.inpaint_mode_active = not self.inpaint_mode_active
            self.current_pid = None

        def reset_scene():
            self.set_cloud(self.read_cloud())
            self.history = EditHistory()
            self.saved_export = None
            dpg.set_value("_edit_status", "Restored the input scene")

        def camera_step(delta):
            idx = dpg.get_value("_camera")
            dpg.set_value(
                "_camera", max(0, min(len(self.train_cameras) - 1, idx + delta))
            )

        def drag_mode_callback(sender):
            self.drag_mode = dpg.get_value(sender)
            print("gaussian_drag_mode = ", self.drag_mode)

        def level_select_callback(sender, app_data):
            level = int(app_data.split("_")[-1])
            cloud = load_level(self.opt.scene, self.opt.output, level)
            if len(cloud._xyz) != len(self.engine._xyz):
                raise ValueError("Hierarchy levels must share the same geometry")
            cloud._xyz, cloud._opacity = self.engine._xyz, self.engine._opacity
            self.cluster_level = level
            self.set_cloud(cloud)

        def open3d_pointcloud_callback(sender):
            state = self.pc_view_state
            if state == "entity" or (
                state == "gaussian" and self.engine.labels is None
            ):
                self.pc_view_state = "off"
                self.pc_view_active = False
                return
            pts = self.engine.get_xyz
            idx = np.arange(0, len(pts), max(1, math.ceil(len(pts) / 200000)))
            self.pc_points = pts[idx].detach().cpu().numpy()
            if state == "off":
                self.pc_colors = (
                    (self.engine.sh[idx, 0] * 0.28209479 + 0.5)
                    .clamp(0, 1)
                    .cpu()
                    .numpy()
                )
                self.pc_view_state = "gaussian"
            else:
                lab = self.engine.labels[idx]
                rng = np.random.default_rng(666)
                palette = rng.random((max(int(lab.max()) + 1, 1), 3))
                self.pc_colors = palette[lab.clip(min=0)]
                self.pc_colors[lab < 0] = 0
                self.pc_view_state = "entity"
            self.pc_view_active = True

        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self.open_ply,
            tag="_open_ply",
            width=620,
            height=430,
            modal=True,
        ):
            dpg.add_file_extension(".ply")
        with dpg.window(
            label="Discard unsaved edits?",
            tag="_discard",
            modal=True,
            show=False,
            no_resize=True,
            no_close=True,
            autosize=True,
            pos=(160, 140),
        ):
            dpg.add_text("The current scene has unsaved changes.")
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Keep editing", callback=lambda: self.resolve_replace(False)
                )
                dpg.add_button(
                    label="Discard changes", callback=lambda: self.resolve_replace(True)
                )
        with dpg.window(
            tag="_control_window",
            no_title_bar=True,
            no_move=True,
            no_resize=True,
            no_collapse=True,
            width=layout.SIDEBAR,
        ):
            dpg.add_text("Scene inspector", tag="_inspector_title")
            name = self.opt.ply.name if self.opt.ply else Path(self.opt.output).name
            dpg.add_text(name, tag="_scene_name", color=layout.MUTED, wrap=286)
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Open PLY...", callback=lambda: dpg.show_item("_open_ply")
                )
                dpg.add_text("", tag="_file_status", color=layout.ACCENT)
            dpg.add_separator()
            dpg.add_text("View", color=layout.ACCENT)
            dpg.add_combo(
                ("Registered", "Orbit"),
                default_value="Registered",
                label="Camera",
                tag="_camera_mode",
                width=158,
                callback=lambda s, v: setattr(
                    self, "known_camera_mode", v == "Registered"
                ),
            )
            with dpg.group(horizontal=True, tag="_camera_nav"):
                dpg.add_button(
                    label="<", tag="_prev", width=32, callback=lambda: camera_step(-1)
                )
                self.known_camera_idx = "_camera"
                dpg.add_slider_int(
                    tag="_camera",
                    width=181,
                    min_value=0,
                    max_value=len(self.train_cameras) - 1,
                    default_value=0,
                    format="View %d",
                )
                dpg.add_button(
                    label=">", tag="_next", width=32, callback=lambda: camera_step(1)
                )
            if self.levels:
                levels = [f"level_{i}" for i in self.levels]
                dpg.add_combo(
                    levels,
                    label="Hierarchy",
                    default_value=levels[0],
                    width=158,
                    tag="_level",
                    callback=level_select_callback,
                )
            dpg.add_combo(
                ("RGB", "Features"),
                tag="_display",
                label="Appearance",
                default_value="RGB",
                width=158,
                callback=lambda s, v: setattr(self, "img_mode", int(v == "Features")),
            )
            dpg.add_separator()
            dpg.add_text("Selection", color=layout.ACCENT)
            methods = self.selection_methods()
            dpg.add_combo(
                methods,
                tag="_method",
                label="Method",
                width=158,
                default_value=methods[0],
                callback=self.choose_method,
            )
            with dpg.group(tag="_prompt_tools", show=not self.pick_entity):
                dpg.add_slider_float(
                    label="Similarity",
                    default_value=0.85,
                    min_value=0,
                    max_value=1,
                    format="%.2f",
                    tag="_ScoreThres",
                    width=158,
                )
                dpg.add_button(
                    label="Select in 3D",
                    tag="_build_selection",
                    callback=select_from_prompts,
                )
            dpg.add_text("", tag="_selection_readout", wrap=282)
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Highlight", tag="_highlight", default_value=True
                )
                dpg.add_button(
                    label="Clear selection", tag="_clear", callback=self.clear_prompts
                )
            dpg.add_separator()
            dpg.add_text("Edit", color=layout.ACCENT)
            dpg.add_checkbox(
                label="Drag selected object",
                tag="_gaussian_drag_mode",
                callback=drag_mode_callback,
            )
            with dpg.collapsing_header(label="Translate by offset", tag="_translation"):
                dpg.add_input_floatx(
                    label="X / Y / Z", tag="_offset", size=3, width=190, format="%.4f"
                )
                dpg.add_button(
                    label="Apply offset",
                    tag="_apply_offset",
                    callback=self.translate_selection,
                )
            dpg.add_button(
                label="Remove selected object",
                tag="_remove",
                callback=self.remove_selection,
            )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Undo",
                    width=85,
                    tag="_undo",
                    callback=lambda: self.undo_redo(),
                )
                dpg.add_button(
                    label="Redo",
                    width=85,
                    tag="_redo",
                    callback=lambda: self.undo_redo(True),
                )
            dpg.add_separator()
            dpg.add_button(
                label="Save edited scene",
                tag="_save_scene",
                width=-1,
                height=32,
                callback=lambda: self.save_edit(),
            )
            dpg.add_button(
                label="Export selected object",
                tag="_export_selection",
                width=-1,
                callback=lambda: self.save_edit(True),
            )
            with dpg.tooltip("_undo"):
                dpg.add_text("Undo the last move or removal (Ctrl+Z)")
            with dpg.tooltip("_redo"):
                dpg.add_text("Redo the last undone edit (Ctrl+Shift+Z or Ctrl+Y)")
            with dpg.tooltip("_save_scene"):
                dpg.add_text("Write a new PLY (Ctrl+S)")
            dpg.add_text("", tag="_edit_status", wrap=282, color=layout.MUTED)
            with dpg.collapsing_header(label="Display and scene options"):
                dpg.add_button(
                    label="Cycle point view",
                    tag="_points",
                    callback=open3d_pointcloud_callback,
                )
                dpg.add_checkbox(
                    label="Binary mask", callback=binary_threshold_callback
                )
                dpg.add_checkbox(label="Mask background", callback=black_bg_callback)
                dpg.add_combo(
                    self.overlays(),
                    tag="_overlay",
                    label="Overlay",
                    width=158,
                    default_value="None",
                    callback=self.show_overlay,
                )
                dpg.add_button(
                    label="Toggle repaired scene",
                    tag="_toggle_repair",
                    enabled=bool(self.opt.inpaint_ply),
                    callback=callback_inpaint3d,
                )
                dpg.add_button(
                    label="Reset scene",
                    callback=lambda: self.confirm_replace(reset_scene),
                )

        if self.debug:
            with dpg.collapsing_header(label="Debug", parent="_control_window"):
                dpg.add_separator()
                dpg.add_text("Camera Pose:")
                dpg.add_text(str(self.camera.pose_movecenter), tag="_log_pose")

        def orbit_available():
            return self.pc_view_active or not self.known_camera_mode

        def wheel(sender, delta):
            if dpg.is_item_hovered("_scene_image") and orbit_available():
                self.camera.scale(delta)
                self.update_camera = True

        def move_handler(sender, pos):
            dx, dy = pos[0] - self.mouse_pos[0], pos[1] - self.mouse_pos[1]
            self.mouse_pos = pos
            if not (dx or dy):
                return
            if self.drag_active:
                iw, ih = dpg.get_item_rect_size("_scene_image")
                delta = drag_delta(
                    self.drag_camera,
                    self.drag_group_center,
                    (pos[0] - self.drag_start_xy[0]) * self.width / iw,
                    (pos[1] - self.drag_start_xy[1]) * self.height / ih,
                )
                self.engine._xyz[self.drag_group_ids] = self.drag_group_orig_xyz + delta
            elif self.moving:
                self.camera.orbit(dx * 30, -dy * 30)
            elif self.moving_middle:
                self.camera.pan(dx * 20, -dy * 20)
            else:
                return
            self.update_camera = True

        def right_click():
            if (
                not dpg.is_item_hovered("_scene_image")
                or self.pc_view_active
                or self.inpaint_mode_active
                or self.drag_active
            ):
                return
            xy = layout.texture_pixel(
                dpg.get_mouse_pos(local=False),
                dpg.get_item_rect_min("_scene_image"),
                dpg.get_item_rect_size("_scene_image"),
                self.width,
                self.height,
            )
            if xy is None:
                return
            if self.pick_entity:
                self.select_entity(*xy)
            else:
                if dpg.get_value("_overlay") != "None":
                    self.show_overlay(None, "None")
                    dpg.set_value("_overlay", "None")
                self.new_click_xy.append(np.array(xy))
                self.new_click = True
                self.click_instance_colors.append(torch.rand(3).cuda() * 0.7 + 0.3)
                self.update_camera = True

        def mouse_left_down():
            if not dpg.is_item_hovered("_scene_image"):
                return
            self.mouse_pos = dpg.get_mouse_pos(local=False)
            if (
                self.drag_mode
                and self.drag_group_ids is not None
                and self.current_camera is not None
                and not self.inpaint_mode_active
                and not self.pc_view_active
            ):
                self.drag_active = True
                self.drag_start_xy = self.mouse_pos
                self.drag_camera = self.current_camera
                self.drag_group_orig_xyz = self.engine._xyz[self.drag_group_ids]
                self.drag_group_center = self.drag_group_orig_xyz.mean(0)
            else:
                self.moving = orbit_available()

        def mouse_left_up():
            self.moving = False
            if self.drag_active:
                self.drag_active = False
                if not torch.equal(
                    self.engine._xyz[self.drag_group_ids], self.drag_group_orig_xyz
                ):
                    self.history.record(
                        "move", self.drag_group_ids, self.drag_group_orig_xyz
                    )
                    dpg.set_value("_edit_status", "Moved selection")
                self.drag_group_orig_xyz = self.drag_group_center = self.drag_camera = (
                    None
                )

        def middle_down():
            self.moving_middle = (
                dpg.is_item_hovered("_scene_image") and orbit_available()
            )
            self.mouse_pos = dpg.get_mouse_pos(local=False)

        held_shortcuts = set()

        def shortcut(sender, key):
            if key in held_shortcuts:
                return
            held_shortcuts.add(key)
            if (
                dpg.is_item_shown("_open_ply")
                or dpg.is_item_shown("_discard")
                or self.drag_active
                or dpg.is_item_active("_offset")
            ):
                return
            if not (
                dpg.is_key_down(dpg.mvKey_LControl)
                or dpg.is_key_down(dpg.mvKey_RControl)
            ):
                return
            if key == dpg.mvKey_S:
                self.save_edit()
            else:
                self.undo_redo(
                    key == dpg.mvKey_Y
                    or dpg.is_key_down(dpg.mvKey_LShift)
                    or dpg.is_key_down(dpg.mvKey_RShift)
                )

        with dpg.handler_registry():
            dpg.add_mouse_wheel_handler(callback=wheel)
            dpg.add_mouse_click_handler(
                dpg.mvMouseButton_Left, callback=mouse_left_down
            )
            dpg.add_mouse_release_handler(
                dpg.mvMouseButton_Left, callback=mouse_left_up
            )
            dpg.add_mouse_click_handler(dpg.mvMouseButton_Middle, callback=middle_down)
            dpg.add_mouse_release_handler(
                dpg.mvMouseButton_Middle,
                callback=lambda: setattr(self, "moving_middle", False),
            )
            dpg.add_mouse_move_handler(callback=move_handler)
            dpg.add_mouse_click_handler(dpg.mvMouseButton_Right, callback=right_click)
            for key in (dpg.mvKey_Z, dpg.mvKey_Y, dpg.mvKey_S):
                dpg.add_key_press_handler(key, callback=shortcut)
                dpg.add_key_release_handler(
                    key, callback=lambda sender, code: held_shortcuts.discard(code)
                )

        dpg.create_viewport(
            title="PanGaussian Studio",
            width=min(1500, max(1080, self.width + 380)),
            height=min(930, max(790, self.height + 150)),
            min_width=820,
            min_height=540,
        )
        layout.install_style()
        dpg.setup_dearpygui()
        dpg.show_viewport()
        layout.fit_viewport(self.width, self.height)
        dpg.set_viewport_resize_callback(
            lambda: layout.fit_viewport(self.width, self.height)
        )
        self.last_render_state = None
        self.refresh_inspector()

    def refresh_inspector(self):
        idx = dpg.get_value("_camera")
        preview = self.pc_view_active or self.inpaint_mode_active
        selected = self.drag_group_ids is not None
        state = (
            idx,
            self.known_camera_mode,
            self.pc_view_state,
            self.inpaint_mode_active,
            self.img_mode,
            self.cluster_level,
            id(self.engine),
            id(self.drag_group_ids),
            self.selection_name,
            len(self.new_click_xy),
            self.pick_entity,
            self.history.version,
            self.history.saved,
            len(self.history.undo_stack),
            len(self.history.redo_stack),
            self.saved_export,
            self.drag_mode,
        )
        if state == self.inspector_state:
            return
        self.inspector_state = state
        editable = selected and not preview
        for tag in (
            "_remove",
            "_apply_offset",
            "_offset",
            "_export_selection",
            "_gaussian_drag_mode",
            "_highlight",
        ):
            dpg.configure_item(tag, enabled=editable)
        dpg.configure_item(
            "_clear", enabled=not preview and (selected or bool(self.new_click_xy))
        )
        dpg.configure_item(
            "_undo", enabled=bool(self.history.undo_stack) and not preview
        )
        dpg.configure_item(
            "_redo", enabled=bool(self.history.redo_stack) and not preview
        )
        dpg.configure_item("_method", enabled=not preview)
        dpg.configure_item("_prompt_tools", show=not self.pick_entity and not preview)
        dpg.configure_item("_build_selection", enabled=bool(self.new_click_xy))
        dpg.configure_item("_overlay", enabled=not preview and len(self.overlays()) > 1)
        registered = self.known_camera_mode and not self.pc_view_active
        dpg.configure_item("_camera_nav", show=registered)
        dpg.configure_item("_prev", enabled=idx > 0)
        dpg.configure_item("_next", enabled=idx < len(self.train_cameras) - 1)
        mode = (
            "Points"
            if self.pc_view_active
            else ("Features" if self.img_mode else "RGB")
        )
        if self.inpaint_mode_active:
            mode = "Repaired " + mode
        camera = self.train_cameras[idx].name if registered else "Free orbit"
        dpg.set_value("_canvas_info", f"{camera}    /    {self.width} x {self.height}")
        dpg.set_value("_canvas_mode", mode)
        if not registered:
            hint = "Left drag to orbit   /   Middle drag to pan   /   Wheel to zoom"
        else:
            hint = (
                "Right-click an object"
                if self.pick_entity
                else "Right-click to add a prompt"
            )
        if editable and self.drag_mode:
            hint = "Left drag to move selection"
        elif self.inpaint_mode_active:
            hint = "Repaired scene preview"
        dpg.set_value("_canvas_hint", hint)
        readout = (
            f"{self.selection_name} / {len(self.drag_group_ids):,} Gaussians"
            if selected
            else (
                f"{len(self.new_click_xy)} prompt(s)"
                if self.new_click_xy
                else "No selection"
            )
        )
        dpg.set_value("_selection_readout", readout)
        dirty = self.history.version != self.history.saved
        dpg.set_value(
            "_file_status",
            "Unsaved edits"
            if dirty
            else ("Saved" if self.saved_export else "Input scene"),
        )
        dpg.configure_item(
            "_file_status", color=(246, 194, 114) if dirty else layout.MUTED
        )

    def draw_scene(self):
        # Navigation and display controls can change without touching the geometry.
        idx = dpg.get_value("_camera")
        state = (
            idx,
            self.known_camera_mode,
            self.img_mode,
            self.pc_view_state,
            self.inpaint_mode_active,
            self.cluster_mode,
            self.entity_label_mode,
            self.fusion_mode,
            self.show_object_cls,
            self.binary_threshold_button,
            self.black_bg_button,
            self.history.version,
            dpg.get_value("_ScoreThres"),
            dpg.get_value("_highlight"),
        )
        if self.update_camera or self.last_render_state != state:
            self.update_camera = False
            if self.pc_view_active:
                self.render_pointcloud_view()
            else:
                cam = (
                    self.train_cameras[idx]
                    if self.known_camera_mode
                    else self.construct_camera()
                )
                self.fetch_data(cam)
            self.last_render_state = state
            if self.debug:
                dpg.set_value("_log_pose", str(self.camera.pose_movecenter))
        self.refresh_inspector()

    def render(self):
        while dpg.is_dearpygui_running():
            dpg.run_callbacks(dpg.get_callback_queue())
            self.draw_scene()
            dpg.render_dearpygui_frame()

    def render_pointcloud_view(self):
        """在 DearPyGui 主窗口中，根据 OrbitCamera 对当前点云做简单 3D 投影，可交互旋转/缩放。"""
        if not hasattr(self, "pc_points") or self.pc_points is None:
            return

        pts = self.pc_points
        cols = self.pc_colors

        if pts.shape[0] == 0:
            return

        # 获取相机的 w2c 矩阵
        if self.camera.rot_mode == 1:
            pose = self.camera.pose_movecenter
        else:
            pose = self.camera.pose_objcenter

        R = pose[:3, :3]
        t = pose[:3, 3]

        # 世界坐标 -> 相机坐标
        pts_cam = (R @ pts.T + t.reshape(3, 1)).T  # [N,3]
        z = pts_cam[:, 2]
        valid = z > 1e-4
        if not np.any(valid):
            self.render_buffer = np.zeros(
                self.width * self.height * 3, dtype=np.float32
            )
            dpg.set_value("_texture", self.render_buffer)
            return

        pts_cam = pts_cam[valid]
        cols_v = cols[valid]
        z = z[valid]

        # 简单 pinhole 投影，使用 OrbitCamera 的 intrinsics
        fx, fy, cx, cy = self.camera.intrinsics
        xs = (pts_cam[:, 0] / z) * fx + cx
        ys = (pts_cam[:, 1] / z) * fy + cy

        H, W = self.height, self.width
        img = np.zeros((H, W, 3), dtype=np.float32)

        xs = np.clip(xs.astype(np.int32), 0, W - 1)
        ys = np.clip(ys.astype(np.int32), 0, H - 1)

        # 按 z 进行排序，后画的点覆盖前面的点
        order = np.argsort(-z)
        img[ys[order], xs[order]] = cols_v[order]

        self.render_buffer = img.reshape(-1)
        dpg.set_value("_texture", self.render_buffer)

    def construct_camera(self):
        pose = (
            self.camera.pose_movecenter
            if self.camera.rot_mode
            else self.camera.pose_objcenter
        )
        world = torch.from_numpy(getWorld2View2(pose[:3, :3], pose[:3, 3])).cuda()
        fy = math.radians(self.camera.fovy)
        fx = focal2fov(fov2focal(fy, self.height), self.width)
        proj = getProjectionMatrix(0.01, 100.0, fx, fy).cuda()
        cfg = self.train_cameras[0].raster.raster_settings._replace(
            viewmatrix=world.T.contiguous(),
            projmatrix=(proj @ world).T.contiguous(),
            campos=world.inverse()[:3, 3],
            tanfovx=math.tan(fx / 2),
            tanfovy=math.tan(fy / 2),
        )
        return View("orbit", self.width, self.height, GaussianRasterizer(cfg))

    def pca(self, features, n_components=3):
        centered = features - features.mean(0)
        _, vectors = torch.linalg.eigh(centered.T @ centered / len(centered))
        return vectors[:, -n_components:].flip(1)

    def do_pca(self):
        sems = self.engine._seg_feature.reshape(-1, 16)
        N, C = sems.shape
        rng = torch.Generator().manual_seed(0)
        randint = torch.randint(0, N, [min(N, 200_000)], generator=rng)
        sem_chosen = torch.nn.functional.normalize(sems[randint], dim=1)
        self.proj_mat = self.pca(sem_chosen, n_components=3)
        print("project mat initialized !")

    @torch.no_grad()
    def fetch_data(self, view_camera):
        # pure-Gaussian inpaint mode: use separate engine and simpler rendering pipeline
        if getattr(self, "inpaint_mode_active", False) and (
            getattr(self, "inpaint_engine", None) is not None
        ):
            self.fetch_data_inpaint(view_camera)
            return

        # 缓存当前用于渲染的 camera，供拖拽时使用
        self.current_camera = view_camera
        outputs = self.engine.render(view_camera, self.bg_color)

        # --- RGB image --- #
        img = outputs["render"].permute(1, 2, 0)  #
        rgb_score = img.clone()

        # --- semantic image --- #
        sems = outputs["extra_attri"].permute(1, 2, 0)
        H, W, C = sems.shape
        sems /= torch.norm(sems, dim=-1, keepdim=True) + 1e-6

        # --- cache per-pixel point indices for 2D->3D lifting in clickmode segment3d --- #
        self.current_pid = None
        try:
            has_pid = "point_id_pixel" in outputs
        except Exception:
            has_pid = False
        if has_pid:
            pid = outputs["point_id_pixel"]
            if pid.dim() == 3:
                pid = pid.squeeze(0)
            if pid.dim() == 1:
                pid = pid.view(H, W)
            self.current_pid = pid

        # --- object_cls_mode: 直接使用 level_1 分类头对 seg_feature 做像素级分类，并用纯彩色 Mask 替换渲染图 --- #
        preds = None
        if (
            self.object_head is not None
            and self.object_head_loaded
            and (self.show_object_cls or self.click_object_mode_button)
        ):
            # segs: [H, W, C] -> [1, C, H, W]
            segs_chw = sems.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
            logits = self.object_head(segs_chw)  # [1, K, H, W]
            preds = torch.argmax(logits, dim=1)[0]  # [H, W]

        if self.show_object_cls and (preds is not None):
            preds_np = preds.detach().cpu().numpy().astype(np.int32)
            K = (
                self.object_cls_colors.shape[0]
                if self.object_cls_colors is not None
                else 0
            )
            if K == 0:
                # 回退：没有颜色表，直接显示原图
                rgb_score = img.clone()
            else:
                # 将每个类别映射到固定颜色
                h, w = preds_np.shape
                vis = np.zeros((h, w, 3), dtype=np.float32)
                # 安全裁剪到 [0, K-1]
                preds_clipped = np.clip(preds_np, 0, K - 1)
                vis = self.object_cls_colors[preds_clipped]
                rgb_score = torch.from_numpy(vis).to(img.device)

        # --- fusion_mode: use local entity labels to restrict candidate prototypes, then argmax --- #
        elif (
            self.fusion_mode
            and (self.entity_labels_tensor is not None)
            and (self.cluster_label_features is not None)
        ):
            # 1) 先用 entity_label 投影得到每个像素的实体标签
            point_id_pixel = outputs["point_id_pixel"]
            pid = point_id_pixel
            if pid.dim() == 3:
                pid = pid.squeeze(0)
            if pid.dim() == 1:
                pid = pid.view(H, W)

            labels_entity = -torch.ones_like(pid, dtype=torch.long)
            valid = pid >= 0
            labels_entity[valid] = self.entity_labels_tensor[pid[valid]]
            labels_entity_np = labels_entity.cpu().numpy()

            # 2) 计算所有 prototype 对每个像素的相似度 sim[label_idx, H, W]
            feat_flat = sems.reshape(-1, C)  # [HW, C]，已归一化
            sim = torch.matmul(self.cluster_label_features, feat_flat.T)  # [L, HW]
            sim = (sim + 1.0) / 2.0
            Lp = self.cluster_label_features.shape[0]
            sim = sim.view(Lp, H, W)

            # 3) 对于每个实体 label，膨胀它的 2D 区域，限定该区域内允许的 prototype
            radius = 5
            struct_neigh = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
            allowed = torch.zeros_like(sim, dtype=torch.bool, device=sim.device)
            for lab in np.unique(labels_entity_np):
                if lab == -1:
                    continue
                if lab not in self.label_to_proto_idx:
                    continue
                k = self.label_to_proto_idx[int(lab)]
                mask = labels_entity_np == lab
                if not mask.any():
                    continue
                dilated = ndimage.binary_dilation(mask, structure=struct_neigh)
                allowed[k] |= torch.from_numpy(dilated).to(sim.device)

            any_allowed = allowed.any(dim=0)  # [H, W]
            sim_masked = sim.clone()
            sim_masked[~allowed] = -1e9

            # 4) 在允许的 prototype 中做 argmax，得到 prototype index 的 label 图
            max_sim, proto_idx = sim_masked.max(dim=0)  # [H, W]
            proto_idx[~any_allowed] = -1

            # 5) 置信度阈值过滤
            thres = dpg.get_value("_ScoreThres")
            if thres > 0.0:
                max_sim_np = max_sim.cpu().numpy()
                labels_np = proto_idx.cpu().numpy()
                labels_np[max_sim_np < thres] = -1
            else:
                labels_np = proto_idx.cpu().numpy()

            # 6) 2D 连通域 + 小区域过滤（与 cluster_mode 相同）
            min_pixels = max(50, int(0.0005 * H * W))
            structure_cc = np.ones((3, 3), dtype=bool)
            for lab in np.unique(labels_np):
                if lab == -1:
                    continue
                mask = labels_np == lab
                if mask.sum() == 0:
                    continue
                labeled_cc, num_cc = ndimage.label(mask, structure=structure_cc)
                if num_cc <= 1:
                    continue
                sizes = ndimage.sum(mask, labeled_cc, index=range(1, num_cc + 1))
                keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= min_pixels]
                if len(keep_ids) == 0:
                    labels_np[mask] = -1
                    continue
                keep_mask = np.isin(labeled_cc, keep_ids)
                labels_np[mask & ~keep_mask] = -1

            origin_image = (img * 255.0).cpu().numpy().astype(np.uint8)
            vis_image = vis_mask(
                origin_image.copy(), labels_np, self.cluster_label_colors
            )
            rgb_score = torch.from_numpy(vis_image.astype(np.float32) / 255.0).to(
                img.device
            )

        # --- entity_label_mode: 直接用 point_id_pixel -> per-point label 映射到像素 --- #
        elif (
            self.entity_label_mode
            and (self.entity_labels_tensor is not None)
            and (self.entity_label_colors is not None)
        ):
            point_id_pixel = outputs["point_id_pixel"]  # [H, W] or [1,H,W]
            pid = point_id_pixel
            if pid.dim() == 3:
                pid = pid.squeeze(0)
            if pid.dim() == 1:
                pid = pid.view(H, W)

            labels_img = -torch.ones_like(pid, dtype=torch.long)
            valid = pid >= 0
            # 直接从 per-point entity labels 中取出像素对应的 label
            labels_img[valid] = self.entity_labels_tensor[pid[valid]]

            labels_np = labels_img.cpu().numpy()

            # --- 2D connected-component filtering: remove small noisy regions for each entity label --- #
            # 与 cluster_mode 使用相同的策略，根据图像大小设置一个最小像素阈值
            min_pixels = max(50, int(0.0005 * H * W))
            structure = np.ones((3, 3), dtype=bool)  # 8-connected
            for lab in np.unique(labels_np):
                if lab == -1:
                    continue
                mask = labels_np == lab
                if mask.sum() == 0:
                    continue
                labeled_cc, num_cc = ndimage.label(mask, structure=structure)
                if num_cc <= 1:
                    continue
                sizes = ndimage.sum(mask, labeled_cc, index=range(1, num_cc + 1))
                keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= min_pixels]
                if len(keep_ids) == 0:
                    labels_np[mask] = -1
                    continue
                keep_mask = np.isin(labeled_cc, keep_ids)
                labels_np[mask & ~keep_mask] = -1

            # 可视化过滤后的标签
            origin_image = (img * 255.0).cpu().numpy().astype(np.uint8)
            vis_image = vis_mask(
                origin_image.copy(), labels_np, self.entity_label_colors
            )
            rgb_score = torch.from_numpy(vis_image.astype(np.float32) / 255.0).to(
                img.device
            )

        elif self.cluster_mode and self.cluster_label_features is not None:
            # --- entity-level cluster mode: use prototype features to segment current view --- #
            feat_flat = sems.reshape(-1, C)
            sim = torch.matmul(self.cluster_label_features, feat_flat.T)  # [L, HW]
            sim = (sim + 1.0) / 2.0
            L = self.cluster_label_features.shape[0]
            sim = sim.view(L, H, W)
            max_sim, labels_img = sim.max(dim=0)
            thres = dpg.get_value("_ScoreThres")
            labels_img[max_sim < thres] = -1

            # --- 2D connected-component filtering: remove small noisy regions for each entity label --- #
            labels_np = labels_img.cpu().numpy()
            # 根据图像大小设置一个最小像素阈值，例如图像面积的 0.05%
            min_pixels = max(50, int(0.0005 * H * W))
            structure = np.ones((3, 3), dtype=bool)  # 8-connected
            for lab in np.unique(labels_np):
                if lab == -1:
                    continue
                mask = labels_np == lab
                if mask.sum() == 0:
                    continue
                labeled_cc, num_cc = ndimage.label(mask, structure=structure)
                if num_cc <= 1:
                    continue
                # 计算每个连通块的像素数
                sizes = ndimage.sum(mask, labeled_cc, index=range(1, num_cc + 1))
                keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= min_pixels]
                if len(keep_ids) == 0:
                    labels_np[mask] = -1
                    continue
                keep_mask = np.isin(labeled_cc, keep_ids)
                # 小块噪声置为背景 -1
                labels_np[mask & ~keep_mask] = -1

            labels_img = torch.from_numpy(labels_np).to(max_sim.device)
            origin_image = (img * 255.0).cpu().numpy().astype(np.uint8)
            vis_image = vis_mask(
                origin_image.copy(), labels_np, self.cluster_label_colors
            )
            rgb_score = torch.from_numpy(vis_image.astype(np.float32) / 255.0).to(
                img.device
            )

        elif len(self.new_click_xy) > 0:
            featmap = sems.reshape(H, W, -1)

            if self.new_click:
                xy = self.new_click_xy[-1]
                new_feat = featmap[int(xy[1]) % H, int(xy[0]) % W, :].reshape(
                    featmap.shape[-1], -1
                )

                # 记录该点击像素对应的 3D 高斯 id，后续在其他视图中仅以该 3D 点投影处作为连通域种子
                anchor_pid = -1
                if self.current_pid is not None:
                    try:
                        pid = self.current_pid
                        if pid.dim() == 3:
                            pid = pid.squeeze(0)
                        if pid.dim() == 1:
                            pid = pid.view(H, W)
                        y_idx = int(xy[1]) % H
                        x_idx = int(xy[0]) % W
                        pid_val = int(pid[y_idx, x_idx].item())
                        if pid_val >= 0:
                            anchor_pid = pid_val
                    except Exception:
                        anchor_pid = -1
                self.click_anchor_pids.append(anchor_pid)

                if len(self.new_click_xy) == 1:
                    self.chosen_feature = new_feat
                else:
                    self.chosen_feature = torch.cat(
                        [self.chosen_feature, new_feat], dim=-1
                    )  # extend to get more prompt features

                # 对于 click_object_mode，在点击发生时缓存当前视角下预测的 object ID
                if self.click_object_mode_button and (preds is not None):
                    H_np, W_np = H, W
                    preds_np = preds.detach().cpu().numpy().astype(np.int32)
                    y = int(xy[1]) % H_np
                    x = int(xy[0]) % W_np
                    obj_id = int(preds_np[y, x])
                    self.click_object_ids.append(obj_id)

                self.prompt_num += 1
                self.new_click = False

            # click_object_mode: 使用固定的 object ID 构造 Mask，视角变化时保持不变
            if (
                self.click_object_mode_button
                and (preds is not None)
                and len(self.click_object_ids) == len(self.new_click_xy)
            ):
                rgb_score = img.clone()
                H_np, W_np = H, W
                preds_np = preds.detach().cpu().numpy().astype(np.int32)

                any_mask = np.zeros((H_np, W_np), dtype=bool)

                for click_idx, xy in enumerate(self.new_click_xy):
                    obj_id = int(self.click_object_ids[click_idx])
                    # 默认忽略背景类别 0
                    if obj_id == 0:
                        continue

                    mask_cls = preds_np == obj_id

                    # 连通域筛选：只保留“靠近原始点击位置”的连通块，以防同类多个实例
                    structure = np.ones((3, 3), dtype=bool)  # 8 连通
                    labeled, num = ndimage.label(mask_cls, structure=structure)

                    # 原始点击位置可能已经不在当前视角内，用最近的可见像素来找连通块
                    y0 = int(self.new_click_xy[click_idx][1]) % H_np
                    x0 = int(self.new_click_xy[click_idx][0]) % W_np
                    if 0 <= y0 < H_np and 0 <= x0 < W_np and mask_cls[y0, x0]:
                        seed_label = labeled[y0, x0]
                    else:
                        # 退化为整类区域
                        seed_label = 0

                    if seed_label != 0:
                        keep = labeled == seed_label
                    else:
                        keep = mask_cls

                    any_mask |= keep

                    if not self.black_bg_button:
                        # 在原图上高亮 Mask
                        click_color = self.click_instance_colors[click_idx]
                        keep_torch = torch.from_numpy(keep).to(img.device).bool()
                        rgb_score[keep_torch] = (
                            img[keep_torch] * 0.3 + click_color * 0.7
                        )

                if self.black_bg_button:
                    # black_bg: Mask 区域显示原图，其余全白
                    mask_torch = torch.from_numpy(any_mask).to(img.device).bool()
                    rgb_score = torch.ones_like(img)
                    rgb_score[mask_torch] = img[mask_torch]

            else:
                # 原始 clickmode：基于语义相似度的 Mask
                # 语义相似度分数: (H, W, C) @ (C, K) -> (H, W, K)
                score_map = featmap @ self.chosen_feature

                # 将余弦相似度从 [-1, 1] 映射到 [0, 1]
                score_map = (score_map + 1.0) / 2  # [-1,1]->[0,1]

                thres = dpg.get_value("_ScoreThres")
                score_binary = score_map > thres

                # 聚合多个点击的相似度，并基于阈值做归一化，用于亮度控制
                score_max = torch.max(score_map, dim=-1).values  # (H, W)
                score_norm = (score_max - thres) / (1 - thres + 1e-6)
                score_norm = torch.clamp(score_norm, 0.0, 1.0)

                # --- 连通域筛选：使用 3D 锚点约束，只保留包含“该点击 3D 高斯投影”的连通区域 --- #
                score_binary_np = score_binary.detach().cpu().numpy()

                # 当前视图的 per-pixel gaussian id
                pid_np = None
                if self.current_pid is not None:
                    try:
                        pid = self.current_pid
                        if pid.dim() == 3:
                            pid = pid.squeeze(0)
                        if pid.dim() == 1:
                            pid = pid.view(H, W)
                        pid_np = pid.detach().cpu().numpy()
                    except Exception:
                        pid_np = None

                for click_idx, xy in enumerate(self.new_click_xy):
                    mask = score_binary_np[..., click_idx]

                    use_anchor = (pid_np is not None) and (
                        click_idx < len(self.click_anchor_pids)
                    )
                    anchor_pid = self.click_anchor_pids[click_idx] if use_anchor else -1

                    if use_anchor and anchor_pid >= 0:
                        # 仅允许与该 3D 高斯投影位置连通的区域保留
                        anchor_mask = pid_np == anchor_pid
                        seed_mask = np.logical_and(mask, anchor_mask)
                        if not seed_mask.any():
                            # 该视图中此 3D 高斯不可见，则该点击在该视图不产生 Mask
                            score_binary_np[..., click_idx] = False
                            continue

                        structure = np.ones((3, 3), dtype=bool)  # 8 连通
                        labeled, num = ndimage.label(mask, structure=structure)
                        seed_labels = labeled[seed_mask]
                        labels_keep = np.unique(seed_labels)
                        labels_keep = labels_keep[labels_keep != 0]
                        if labels_keep.size == 0:
                            score_binary_np[..., click_idx] = False
                            continue
                        keep = np.isin(labeled, labels_keep)
                        score_binary_np[..., click_idx] = keep
                    else:
                        # 回退：使用原始点击像素作为连通域种子
                        y = int(xy[1]) % H
                        x = int(xy[0]) % W
                        if not mask[y, x]:
                            continue
                        structure = np.ones((3, 3), dtype=bool)  # 8 连通
                        labeled, num = ndimage.label(mask, structure=structure)
                        seed_label = labeled[y, x]
                        if seed_label == 0:
                            continue
                        keep = labeled == seed_label
                        score_binary_np[..., click_idx] = keep
                score_binary = torch.from_numpy(score_binary_np).to(score_binary.device)

                # 保存所有点击并集的 2D mask，用于 clickmode 下的 segment3d
                self.last_click2d_mask = score_binary.any(dim=-1)  # (H, W) bool

                rgb_score = img.clone()
                if self.black_bg_button:
                    # 全白模式：根据相似度分数逐步加亮/变暗，Mask 外全白
                    any_mask = score_binary.any(dim=-1)  # (H, W)
                    brightness = score_norm * any_mask.float()  # [0,1]
                    bg = torch.ones_like(img)
                    rgb_score = bg * (
                        1.0 - brightness.unsqueeze(-1)
                    ) + img * brightness.unsqueeze(-1)
                else:
                    # 高亮模式：在原图上用随机颜色高亮 Mask
                    for click_idx in range(len(self.new_click_xy)):
                        click_score_map = score_binary[..., click_idx]
                        click_color = self.click_instance_colors[click_idx]
                        rgb_score[click_score_map] = (
                            img[click_score_map] * 0.3 + click_color * 0.7
                        )

            if self.segment3d_flag:
                self.segment3d_flag = False

                # click_object_mode 下：使用 3D 分类头在高斯特征上做分类 + 凸包扩张 + 实体标签多数投票 + 几何过滤
                if (
                    self.click_object_mode_button
                    and (self.object_head is not None)
                    and self.object_head_loaded
                    and len(self.click_object_ids) > 0
                ):
                    feat_pts = self.engine._seg_feature.reshape(-1, 16)  # [N, C]
                    feat_pts = feat_pts / (feat_pts.norm(dim=-1, keepdim=True) + 1e-6)

                    head = self.object_head
                    W = head.weight.view(head.out_channels, -1).to(
                        feat_pts.device
                    )  # [K, C]
                    b = head.bias.to(feat_pts.device)  # [K]

                    # logits3d: [N, K], prob_obj3d: [N, K]
                    logits3d = feat_pts @ W.t() + b[None, :]
                    prob_obj3d = torch.softmax(logits3d, dim=1)

                    # 从点击缓存中收集有效类别 ID（>0 且 <K）
                    K = prob_obj3d.shape[1]
                    valid_ids = sorted(
                        {int(i) for i in self.click_object_ids if 0 < int(i) < K}
                    )
                    if len(valid_ids) == 0:
                        print(
                            "[Drag] click_object_mode segment3d: no valid object ids."
                        )
                        self.no_match()
                    else:
                        selected_obj_ids = torch.tensor(
                            valid_ids, device=prob_obj3d.device, dtype=torch.long
                        )
                        removal_thresh = dpg.get_value("_ScoreThres")

                        # prob_obj3d[:, selected_obj_ids] > removal_thresh -> [N, M]
                        selected_probs = prob_obj3d[:, selected_obj_ids]
                        mask = selected_probs > removal_thresh
                        # 在类别维做 any：属于任一选定类别且概率超过阈值就选中
                        mask3d_base = mask.any(dim=1)  # [N] bool

                        # 使用 3D 几何（凸包）扩张区域
                        mask3d_hull = mask3d_base.clone()
                        if mask3d_hull.any():
                            xyz = self.engine._xyz.detach()
                            mask3d_convex = points_inside_convex_hull(
                                xyz, mask3d_hull, outlier_factor=1.0
                            )
                            mask3d_hull = torch.logical_or(mask3d_hull, mask3d_convex)

                        mask3d_nohull = mask3d_base.clone()

                        # 使用上一层实体标签进行多数投票过滤：只保留主流 label，对少数 label 点清除
                        if self.entity_labels_prev_tensor is None:
                            self.init_prev_entity_labels()
                        if self.entity_labels_prev_tensor is not None:
                            candidate_ids = torch.nonzero(
                                mask3d_hull, as_tuple=False
                            ).view(-1)
                            if candidate_ids.numel() > 0:
                                labels_prev_all = self.entity_labels_prev_tensor
                                labels_prev = labels_prev_all[candidate_ids]
                                unique_labels, counts = torch.unique(
                                    labels_prev, return_counts=True
                                )
                                # 选择出现次数最多的 label 作为主流 label
                                majority_label = unique_labels[counts.argmax()]
                                keep_label_mask = labels_prev_all == majority_label
                                # 仅保留主流 label 对应的点，其余少数 label 置为 False
                                mask3d_hull = mask3d_hull & keep_label_mask
                                mask3d_nohull = mask3d_nohull & keep_label_mask

                        # 进一步做几何一致性过滤：剔除距离中心过远或缩放异常大的高斯（边缘长条噪声）
                        candidate_ids = torch.nonzero(mask3d_hull, as_tuple=False).view(
                            -1
                        )
                        if candidate_ids.numel() > 0:
                            xyz_all = self.engine._xyz.detach()
                            xyz_sel = xyz_all[candidate_ids]
                            center = xyz_sel.mean(dim=0)
                            dists = torch.norm(xyz_sel - center, dim=1)

                            scaling_all = self.engine._scaling.detach()
                            if scaling_all.shape[0] == xyz_all.shape[0]:
                                scale_sel = scaling_all[candidate_ids]
                                scale_norm = torch.norm(scale_sel, dim=1)
                                scale_median = torch.median(scale_norm)
                                scale_thresh = scale_median * 2.5

                                if dists.numel() > 0:
                                    dists_sorted, _ = torch.sort(dists)
                                    edge_ratio = 0.25
                                    edge_start = int(
                                        (1.0 - edge_ratio) * dists_sorted.numel()
                                    )
                                    edge_start = max(
                                        0, min(edge_start, dists_sorted.numel() - 1)
                                    )
                                    dist_edge_thresh = dists_sorted[edge_start]
                                    edge_mask = dists >= dist_edge_thresh
                                else:
                                    edge_mask = torch.zeros_like(
                                        dists, dtype=torch.bool
                                    )

                                remove_mask = edge_mask & (scale_norm > scale_thresh)
                                keep_mask_geo = ~remove_mask
                            else:
                                # 如果 scaling 尺寸不匹配，退化为仅按距离过滤
                                keep_mask_geo = torch.ones_like(dists, dtype=torch.bool)

                            keep_ids_geo = candidate_ids[keep_mask_geo]
                            mask3d_geo = torch.zeros_like(mask3d_hull, dtype=torch.bool)
                            if keep_ids_geo.numel() > 0:
                                mask3d_geo[keep_ids_geo] = True
                            mask3d_hull = mask3d_hull & mask3d_geo
                            mask3d_nohull = mask3d_nohull & mask3d_geo

                        selected_ids = torch.where(mask3d_nohull)[0]
                        if len(selected_ids):
                            self.set_selection(selected_ids, "Object-head selection")
                        else:
                            self.no_match()

                else:
                    # clickmode 下：直接在 3D 上利用点击语义相似度确定 mask3d，然后用凸包做 3D 扩张
                    feat_pts = self.engine._seg_feature.reshape(-1, 16)  # [N, C]
                    feat_pts = feat_pts / (feat_pts.norm(dim=-1, keepdim=True) + 1e-6)

                    # 1) 基于点击特征的 3D 相似度阈值，得到初始 mask3d_base
                    score_pts = feat_pts @ self.chosen_feature  # [N, K]
                    score_pts = (score_pts + 1.0) / 2
                    thres3d = dpg.get_value("_ScoreThres")
                    mask3d_base = (score_pts > thres3d).sum(dim=1) > 0  # [N] bool

                    if not mask3d_base.any():
                        print(
                            "[Drag] No 3D gaussians selected by clickmode-based segment3d (similarity only)."
                        )
                        self.no_match()
                    else:
                        # 2) 对 3D 相似度选中的集合做凸包扩张，得到平滑的 3D 区域
                        mask3d_hull = mask3d_base.clone()
                        if mask3d_hull.any():
                            xyz = self.engine._xyz.detach()
                            mask3d_convex = points_inside_convex_hull(
                                xyz, mask3d_hull, outlier_factor=1.0
                            )
                            mask3d_hull = torch.logical_or(mask3d_hull, mask3d_convex)

                        selected_ids = torch.nonzero(mask3d_hull, as_tuple=False).view(
                            -1
                        )
                        if len(selected_ids):
                            self.set_selection(selected_ids, "Feature selection")
                        else:
                            self.no_match()

        canvas = rgb_score
        if self.img_mode:
            canvas = (sems @ self.proj_mat * 0.5 + 0.5).clamp_(0, 1).mul_(0.7).add_(0.3)
        if (
            self.selection_mask is not None
            and self.current_pid is not None
            and dpg.get_value("_highlight")
        ):
            pid = self.current_pid.long()
            selected = (pid >= 0) & self.selection_mask[pid.clamp_min(0)]
            accent = img.new_tensor([0.35, 0.90, 0.80])
            canvas[selected] = canvas[selected] * 0.75 + accent * 0.25
            outside = (~selected).float()[None, None]
            edge = selected & (
                torch.nn.functional.max_pool2d(outside, 3, 1, 1)[0, 0] > 0
            )
            canvas[edge] = accent
        self.render_buffer = canvas.contiguous().cpu().numpy().reshape(-1)
        dpg.set_value("_texture", self.render_buffer)

    @torch.no_grad()
    def fetch_data_inpaint(self, view_camera):
        if self.inpaint_engine is None:
            return

        outputs = self.inpaint_engine.render(view_camera, self.bg_color)
        img = outputs["render"].permute(1, 2, 0).clip(0, 1)
        rgb_score = img.clone()

        if self.img_mode == 0:
            self.render_buffer = rgb_score.cpu().numpy().reshape(-1)
        elif self.img_mode == 1:
            if "point_weight_pixel" in outputs:
                pixel_weight = (
                    outputs["point_weight_pixel"]
                    .squeeze()
                    .clamp(0, 1)
                    .detach()
                    .cpu()
                    .numpy()
                )
                cmap = "Spectral"
                cm = matplotlib.colormaps[cmap]
                pixel_weight = cm(pixel_weight, bytes=False)[:, :, 0:3]
                self.render_buffer = pixel_weight.reshape(-1).astype(np.float32)
            else:
                self.render_buffer = rgb_score.cpu().numpy().reshape(-1)

        dpg.set_value("_texture", self.render_buffer)


def main():
    parser = ArgumentParser(description="Select, move, remove and export 3D Gaussians.")
    parser.add_argument(
        "--scene", required=True, type=Path, help="registered COLMAP scene"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--output", type=Path, help="trained hierarchy directory")
    source.add_argument(
        "--ply", type=Path, help="standalone semantic or edited Gaussian PLY"
    )
    parser.add_argument("--exports-dir", type=Path, default=Path("edits"))
    parser.add_argument(
        "--inpaint-ply", type=Path, help="optional repaired 3DGS PLY to preview"
    )
    args = parser.parse_args()
    opt = CONFIG()
    vars(opt).update(vars(args))
    gui = GaussianSplattingGUI(opt)
    try:
        gui.render()
    finally:
        dpg.destroy_context()


if __name__ == "__main__":
    main()
