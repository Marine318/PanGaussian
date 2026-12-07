<p align="center">
  <a href="https://marine318.github.io/PanGaussian/"><img src="docs/assets/project-banner.png" width="100%" alt="PanGaussian, AAAI 2027. A typewriter point cloud shown in appearance and fine-part colors."></a>
</p>

<h1 align="center">Beyond Rendering</h1>

<p align="center"><strong>Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing</strong><br>
AAAI 2027 · Original PyTorch implementation</p>

<p align="center">Tao Ma<sup>1,2</sup> · Chaohui Yu<sup>3,4</sup> · Shu-Yu Chen<sup>2</sup> · Fan Wang<sup>3</sup> · Yu-Kun Lai<sup>5</sup> · Lin Gao<sup>1,2</sup></p>

<p align="center">
  <a href="https://marine318.github.io/PanGaussian/"><strong>Project Page</strong></a> &nbsp;·&nbsp;
  <a href="https://marine318.github.io/PanGaussian/assets/paper.pdf">Paper PDF</a> &nbsp;·&nbsp;
  <a href="https://github.com/Marine318/PanGaussian">PyTorch code</a> &nbsp;·&nbsp;
  <a href="https://github.com/IGLICT/PanGaussian_Jittor">Jittor code</a>
</p>

<details>
<summary>Author affiliations</summary>

1. University of Chinese Academy of Sciences
2. Institute of Computing Technology, Chinese Academy of Sciences
3. DAMO Academy, Alibaba Group
4. Hupan Lab
5. School of Computer Science &amp; Informatics, Cardiff University

</details>

PanGaussian transfers masks from posed images to a frozen Gaussian point cloud. In the desktop editor, a selection follows the same object across cameras. Select a whole object or one of its parts to translate it, remove it, or export it as a PLY.

| Explore the paper | Run the PyTorch implementation |
| --- | --- |
| [Compare photographs and predicted masks](https://marine318.github.io/PanGaussian/#explore) | [Install PyTorch and the rasterizer](#install-pytorch-and-the-rasterizer) |
| [Rotate the hierarchical Gaussian point clouds](https://marine318.github.io/PanGaussian/#point-clouds) | [Train a hierarchy](#train-a-hierarchy) |
| [Watch the editing demos](https://marine318.github.io/PanGaussian/#demos) | [Open a trained scene in the editor](#open-a-trained-scene) |

The [Jittor implementation](https://github.com/IGLICT/PanGaussian_Jittor) uses the same scene and mask conventions. Access to its GitHub repository is required.

## Install PyTorch and the rasterizer

Use Linux, Python 3.10 or newer and an NVIDIA GPU. The desktop editor also needs an OpenGL-capable X11 display. Install a CUDA-enabled build of PyTorch and a matching CUDA toolkit with `nvcc`. The extension builds against the active Python environment.

```bash
git clone https://github.com/Marine318/PanGaussian.git
cd PanGaussian
python -m pip install setuptools wheel ninja
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization-weight
```

## Open a trained scene

```bash
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

![PyTorch desktop editor with selection and scene-editing controls](docs/assets/studio-pytorch.webp)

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

### Fit an object repair

Export the selected object, remove it, then save the edited scene. Supply background-filled RGB images from the same cameras, stored as `repaired_views/CAMERA_NAME.png`. The repair command fits the positions, base colors and opacities of visible Gaussians near the selection to those images. It preserves row order, semantic labels and the removal of the selected object. The repaired images can be prepared with an external image editor or inpainter.

```bash
python refine_repair.py --scene scenes/my_scene --edited edits/scene.ply \
  --selection edits/selection.ply --images repaired_views --output edits/repaired.ply
python semantic_gui.py --scene scenes/my_scene --ply edits/scene.ply --inpaint-ply edits/repaired.ply
```

## Train a hierarchy

A scene directory contains a trained 3DGS `point_cloud.ply`, undistorted images under `images/`, and a COLMAP PINHOLE or SIMPLE_PINHOLE model under `sparse/0/` (text or binary). Preserve the relative camera image names throughout.

For prepared instance masks, place boolean stacks of shape `(count, height, width)` under the `arr_0` key in `sam/FRAME_e.npz`. For finer levels add `sam/FRAME_sam3.npz`. Nested image names use matching subdirectories. Legacy `*_nms.npz` candidates are also supported.

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --skip-masks --levels 3
```

The wrapper uses the frozen-field training configuration with reciprocal mask association, a squared prototype anchor and bounded camera storage. Set `--levels 1` to train entities only. Use `--cache-dir DIR` for reusable mask projections, `--scratch DIR` for temporary mappings and `--no-write-ply` to keep just the field, labels and hierarchy metadata. The editor reads either output format. Run `python train_pangaussian.py --help` for lower-level options.

### Generate masks from images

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

## Transfer a prompt across views

Supply two grayscale PNGs the same size as the reference image. Mark foreground pixels white in the first image and background pixels white in the second. The command sets the threshold from those marks and writes binary PNG masks for the requested views. Camera names are registered image names without their extension.

```bash
python query_masks.py --scene scenes/my_scene --model runs/my_scene --level 0 \
  --reference frame_001 --positive foreground.png --negative background.png \
  --views frame_002 frame_003 --output masks
```

Spatial matching uses backprojected depth rendered by the frozen Gaussians. Set `--decay` for the coordinate scale of the scene. The scorer processes bounded blocks; `--max-anchors` optionally limits the points sampled from very dense prompts.

## Headless selection

```bash
python render_hierarchy.py --scene scenes/my_scene --model runs/my_scene \
  --views frame_001 frame_002 --click frame_001 320 240 0 \
  --extract edits/object.ply --output previews
```

The click arguments are view name, horizontal pixel, vertical pixel and hierarchy level. The preview shows the same selected entity across the requested cameras.

## Citation

```bibtex
@inproceedings{ma2027pangaussian,
  title     = {Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing},
  author    = {Ma, Tao and Yu, Chaohui and Chen, Shu-Yu and Wang, Fan and Lai, Yu-Kun and Gao, Lin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

PanGaussian contributions are available for non-commercial research. Third-party components retain their upstream terms. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
