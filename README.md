<h1 align="center"><img src="docs/assets/icon.png" alt="" width="44" align="absmiddle"> PanGaussian</h1>

<p align="center"><img src="docs/assets/research-partners.png" width="500" alt="Institute of Computing Technology, Chinese Academy of Sciences · Alibaba DAMO Academy · Alibaba Group"></p>

<p align="center"><strong>Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing</strong></p>

<p align="center">Tao Ma · Chaohui Yu · Shu-Yu Chen · Fan Wang · Yu-Kun Lai · Lin Gao<br>
<strong>AAAI 2027</strong> &nbsp; / &nbsp; Original PyTorch implementation</p>

<p align="center">
  <a href="https://marine318.github.io/PanGaussian/"><strong>Project page ↗</strong></a> &nbsp; / &nbsp;
  <a href="https://marine318.github.io/PanGaussian/assets/paper.pdf">Paper PDF</a> &nbsp; / &nbsp;
  <a href="https://github.com/Marine318/PanGaussian">PyTorch</a> &nbsp; / &nbsp;
  <a href="https://github.com/IGLICT/PanGaussian_Jittor">Jittor</a>
</p>

<table align="center">
    <thead><tr><th scope="col" width="50%">Gaussian point cloud</th><th scope="col" width="50%">3DGS rendering</th></tr></thead>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">Original color</th></tr>
      <tr>
        <td><a href="docs/assets/room0-30-cloud-rgb.webp"><img src="docs/assets/room0-30-cloud-rgb.webp" width="100%" alt="Gaussian point cloud, original color, armchairs view"></a></td>
        <td><a href="docs/assets/room0-30-render.webp"><img src="docs/assets/room0-30-render.webp" width="100%" alt="3DGS rendering, original color, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L0 · Coarse segmentation</th></tr>
      <tr>
        <td><a href="docs/assets/room0-30-cloud-l0.webp"><img src="docs/assets/room0-30-cloud-l0.webp" width="100%" alt="Gaussian point cloud, l0 · coarse segmentation, armchairs view"></a></td>
        <td><a href="docs/assets/room0-30-splat-l0.webp"><img src="docs/assets/room0-30-splat-l0.webp" width="100%" alt="3DGS rendering, l0 · coarse segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L1 · Middle segmentation</th></tr>
      <tr>
        <td><a href="docs/assets/room0-30-cloud-l1.webp"><img src="docs/assets/room0-30-cloud-l1.webp" width="100%" alt="Gaussian point cloud, l1 · middle segmentation, armchairs view"></a></td>
        <td><a href="docs/assets/room0-30-splat-l1.webp"><img src="docs/assets/room0-30-splat-l1.webp" width="100%" alt="3DGS rendering, l1 · middle segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L2 · Fine segmentation</th></tr>
      <tr>
        <td><a href="docs/assets/room0-30-cloud.webp"><img src="docs/assets/room0-30-cloud.webp" width="100%" alt="Gaussian point cloud, l2 · fine segmentation, armchairs view"></a></td>
        <td><a href="docs/assets/room0-30-splat-l2.webp"><img src="docs/assets/room0-30-splat-l2.webp" width="100%" alt="3DGS rendering, l2 · fine segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
</table>

<p align="center"><em><strong>Replica Room-0.</strong> The original PyTorch model, seen from one camera. Each segmentation row uses the same label colors across both columns.</em><br>
<a href="https://marine318.github.io/PanGaussian/#room-comparison">Compare three viewpoints</a> &nbsp;·&nbsp; <a href="https://marine318.github.io/PanGaussian/#point-clouds">Rotate the room in 3D</a> &nbsp;·&nbsp; <a href="https://marine318.github.io/PanGaussian/#explore">Inspect the masks</a></p>

We associate 2D masks across registered camera views, then learn a hierarchy of objects and parts on a frozen Gaussian point cloud. Selecting an entity in one view selects the same 3D points throughout the scene.

[Installation](#installation) · [Training](#train-on-a-scene) · [Desktop editor](#desktop-editor) · [Prompt transfer](#transfer-a-prompt) · [Citation](#citation)

## Installation

Use Linux, Python 3.10 or newer, and an NVIDIA GPU. Install CUDA-enabled PyTorch and a matching CUDA toolkit with `nvcc` before building the rasterizer. The desktop editor needs an OpenGL-capable X11 display.

```bash
git clone https://github.com/Marine318/PanGaussian.git
cd PanGaussian
python -m pip install setuptools wheel ninja
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization-weight
```

## Train on a scene

Start with a trained 3DGS reconstruction, registered images and their 2D masks.

```text
scenes/my_scene/
├── point_cloud.ply             # trained 3DGS
├── images/frame_001.png        # undistorted camera images
├── sparse/0/                   # registered COLMAP cameras and poses
└── sam/
    ├── frame_001_e.npz         # entity masks
    └── frame_001_sam3.npz      # finer masks, when available
```

Use a COLMAP `PINHOLE` or `SIMPLE_PINHOLE` model in text or binary format. Each mask file holds an `arr_0` boolean array of shape `(count, height, width)`. Keep the image basenames and any subdirectories. Legacy `*_nms.npz` files are also accepted for the finer masks.

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --skip-masks --levels 3
```

Use `--levels 1` for whole entities. With finer masks, `--levels 3` fits the additional part levels inside each parent. Pass `--cache-dir DIR` to reuse mask projections and `--scratch DIR` to place temporary memory-mapped arrays on another disk. With `--no-write-ply`, the editor reads the learned features and labels alongside the original PLY.

<details>
<summary>Generate the 2D masks with CropFormer and SAM3</summary>

Install CropFormer and SAM3 in their own compatible environments, with local checkpoints. Point `CROPFORMER_ROOT` at the directory containing the `mask2former` package and CropFormer configs. Point `SAM3_ROOT` at a SAM3 source checkout if using a source installation. The wrapper runs both predictors before training.

```bash
export CROPFORMER_ROOT=/path/to/CropFormer
export CROPFORMER_CHECKPOINT=/path/to/cropformer.pth
export CROPFORMER_PYTHON=/path/to/cropformer-env/bin/python
export SAM3_CHECKPOINT=/path/to/sam3.pt
export SAM3_ROOT=/path/to/sam3
export SAM3_PYTHON=/path/to/sam3-env/bin/python
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene
```

Set `CROPFORMER_CONFIG` for a custom model configuration. Each adapter can also be run separately. [CropFormer](https://github.com/qqlu/Entity) · [SAM3](https://github.com/facebookresearch/sam3)

</details>

## Desktop editor

```bash
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

![PyTorch editor showing the reconstructed scene, selected entity and editing controls.](docs/assets/studio-pytorch.webp)

Choose **Entity** and right-click the object. Step to another camera to inspect the same selection. **Drag selected object** moves it in the image plane. **Remove selected object** hides it across views. **Save edited scene** writes a full PLY, and **Export selected object** writes just the selection.

<details>
<summary>Camera controls, feature prompts and undo</summary>

The editor reads `hierarchy_level/level_K/features.npy` with the original Gaussian PLY, or a semantic PLY under `point_cloud/level_K/Final/`. Entity picking and entity colors use `entity_labels.npy` when present. Object-class controls use an optional trained classification head at the corresponding level.

| Action | Controls |
|---|---|
| Navigate | Step through registered cameras with **<** and **>** or the view slider. Choose **Orbit** to rotate with left drag, pan with middle drag and zoom with the wheel. The canvas fits the window and preserves the image aspect ratio. |
| Select | Under **Method**, choose **Entity** and right-click the object. Its outline and Gaussian count follow the selection across views. Choose **Feature prompts** to add points with right-click, adjust **Similarity** and apply **Select in 3D**. |
| Move | Enable **Drag selected object** and left-drag in the image plane. For a precise translation, expand **Translate by offset**, enter X, Y and Z in world-space scene units, and choose **Apply offset**. |
| Remove and undo | **Remove selected object** hides the selection in every view. Undo with **Ctrl+Z** and redo with **Ctrl+Shift+Z** or **Ctrl+Y**. History follows the geometry across hierarchy levels and retains up to 12 recent edits under a 128 MiB target. One larger edit can occupy the history on its own. |
| Save | **Save edited scene** (**Ctrl+S**) writes a new full PLY. **Export selected object** writes only the selection. The inspector shows unsaved changes and asks before opening another PLY or resetting a modified scene. |
| Inspect appearance | Choose **RGB** or **Features**, or use **Display and scene options** for label overlays, the point view and a repaired scene preview. The renderer waits for changes while the view is idle. |

Reopen an export using **Open PLY...** or with `python semantic_gui.py --scene scenes/my_scene --ply edits/edited.ply`, substituting the saved filename. To inspect an already repaired scene from the same cameras, supply `--inpaint-ply repaired.ply` and use **Toggle repaired scene**.

</details>

<details>
<summary>Repair the background after removing an object</summary>

Export the selected object, remove it, then save the edited scene. Supply background-filled RGB images from the same cameras, stored as `repaired_views/CAMERA_NAME.png`. The repair command fits the positions, base colors and opacities of visible Gaussians near the selection to those images. It preserves row order, semantic labels and the removal of the selected object. The repaired images can be prepared with an external image editor or inpainter.

```bash
python refine_repair.py --scene scenes/my_scene --edited edits/scene.ply \
  --selection edits/selection.ply --images repaired_views --output edits/repaired.ply
python semantic_gui.py --scene scenes/my_scene --ply edits/scene.ply --inpaint-ply edits/repaired.ply
```

</details>

## Transfer a prompt

![Three PyTorch predictions from camera 277, showing the toy vehicle, the rabbit in its bucket and its ears.](docs/assets/dozer-selections.jpg)

Supply two grayscale images at the reference camera’s resolution. Mark the foreground in white in one image and the background in white in the other. The command writes a binary mask for each requested camera. Use registered image names without their extensions.

```bash
python query_masks.py --scene scenes/my_scene --model runs/my_scene --level 0 \
  --reference frame_001 --positive foreground.png --negative background.png \
  --views frame_002 frame_003 --output masks
```

The reference marks set the threshold. Use `--decay` to adjust the spatial scale and `--max-anchors` to bound the number of points sampled from dense prompts.

<details>
<summary>Extract a selected object without opening the editor</summary>

```bash
python render_hierarchy.py --scene scenes/my_scene --model runs/my_scene \
  --views frame_001 frame_002 --click frame_001 320 240 0 \
  --extract edits/object.ply --output previews
```

The click arguments are view name, horizontal pixel, vertical pixel and hierarchy level. The preview shows the same selected entity across the requested cameras.

</details>

## Citation

```bibtex
@inproceedings{ma2027pangaussian,
  title     = {Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing},
  author    = {Ma, Tao and Yu, Chaohui and Chen, Shu-Yu and Wang, Fan and Lai, Yu-Kun and Gao, Lin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

<details>
<summary>Author affiliations</summary>

Tao Ma (1, 2), Chaohui Yu (3, 4), Shu-Yu Chen (2), Fan Wang (3), Yu-Kun Lai (5), Lin Gao (1, 2).

1. University of Chinese Academy of Sciences
2. Institute of Computing Technology, Chinese Academy of Sciences
3. DAMO Academy, Alibaba Group
4. Hupan Lab
5. School of Computer Science & Informatics, Cardiff University

</details>

## License

PanGaussian is licensed for non-commercial research. Third-party components retain their upstream licenses. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

The companion [Jittor repository](https://github.com/IGLICT/PanGaussian_Jittor) currently requires repository access.
