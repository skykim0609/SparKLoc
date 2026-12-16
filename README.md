# SparKLoc: Sparse Key-Gaussian Matching for 3D Gaussian-Based Visual Localization

Official implementation of **"SparKLoc: Sparse Key-Gaussian Matching for 3D Gaussian-Based Visual Localization"**,
IEEE Robotics and Automation Letters, 2026 ([paper](https://ieeexplore.ieee.org/abstract/document/11685332)).

<p align="center">
  <img src="assets/teaser.webp" alt="SparKLoc overview" width="85%">
</p>

SparKLoc localizes a query image in a 3D Gaussian Splatting (3DGS) map. A sparse set of *key Gaussians* is selected
from the map and given learned descriptors. A cross-modal matcher matches them against the DINOv2 feature map of the
query, which gives 2D–3D correspondences and a coarse pose estimate $\hat{T}$ by PnP-RANSAC. The map is then rendered at
$\hat{T}$, and image matching between the query and the rendering refines it to the final estimate $\hat{T}^*$.

## Contents

1. [Environment setup](#environment-setup)
2. [Dataset preparation](#dataset-preparation)
3. [Training](#training)
4. [Localization](#localization)
5. [License](#license)
6. [Citation](#citation)

## Environment setup

Tested on Ubuntu with Python 3.12, CUDA 12.4 and PyTorch 2.6. Building the CUDA extensions needs the CUDA 12.4
toolkit (`nvcc`), matching the PyTorch build.

```bash
git clone --recursive https://github.com/skykim0609/SparKLoc.git
cd SparKLoc
# if cloned without --recursive:
git submodule update --init --recursive

conda env create -f environment.yml
conda activate sparkloc

# CUDA extensions (diff-gauss rasterizer, simple-knn, tiny-cuda-nn), built against the installed PyTorch
pip install --no-build-isolation ./third_party/diff-gauss ./third_party/simple-knn \
    "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
```

The CUDA extensions are installed in a second step because they compile against the PyTorch that
`environment.yml` installs.

MASt3R and DUSt3R are used from the `third_party/mast3r` submodule and are not installed as packages. Run every command
in this README from the repository root, with the submodules on the Python path:

```bash
export PYTHONPATH=$PWD:$PWD/third_party/mast3r:$PWD/third_party/mast3r/dust3r
```

Optionally, compile the RoPE CUDA kernel of CroCo for faster MASt3R inference
(`cd third_party/mast3r/dust3r/croco/models/curope && python setup.py build_ext --inplace`).

### Pretrained models

Put the checkpoints under `fm_models/checkpoints/` (the paths are set in the configs by `fm_checkpoint_dir` and
`mast3r_chk_dir`):

```
fm_models/checkpoints/
├── dinov2/dinov2_vits14_reg4_pretrain.pth
└── mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

```bash
mkdir -p fm_models/checkpoints/dinov2 fm_models/checkpoints/mast3r
wget -P fm_models/checkpoints/dinov2 https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
wget -P fm_models/checkpoints/mast3r https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

DeDoDe and LightGlue weights (for the `dedode` refiner) are downloaded by kornia on first use.

### Preprocessing environment (Cambridge Landmarks only)

Cambridge Landmarks preprocessing masks out dynamic objects and the sky with
[Mask2Former](https://github.com/facebookresearch/Mask2Former) panoptic segmentation. detectron2 and Mask2Former's
compiled `MSDeformAttn` op do not build against the PyTorch of the main environment, so this step uses a dedicated
environment, specified by `requirements_det2.txt` (Python 3.8, PyTorch 2.1 with CUDA 11.8). Compiling detectron2 and
`MSDeformAttn` needs the CUDA **11.8** toolkit (`nvcc`) and a gcc version it supports (tested with gcc 11).

```bash
conda create -n sparkloc_det2 python=3.8 -y && conda activate sparkloc_det2
export CUDA_HOME=/usr/local/cuda-11.8          # CUDA 11.8 toolkit, matching the PyTorch build
pip install -r requirements_det2.txt

# detectron2, built from source against the installed PyTorch
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git@fd27788985af0f4ca800bca563acdb700bb890e2"

# Mask2Former checkout (imported from the checkout, not installed) and its MSDeformAttn CUDA op
git clone https://github.com/facebookresearch/Mask2Former.git <mask2former_root>
git -C <mask2former_root> checkout 9b0651c6c1d5b3af2e6da0589b719c514ec0d69a
cd <mask2former_root>/mask2former/modeling/pixel_decoder/ops && sh make.sh && cd -

# COCO panoptic Swin-L checkpoint, into the checkout
wget -P <mask2former_root> https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_large_IN21k_384_bs16_100ep/model_final_f07440.pkl
```

To check the installation:

```bash
python -c "import torch, detectron2, MultiScaleDeformableAttention; print(torch.cuda.is_available())"
```

`MultiScaleDeformableAttention` must be imported after `torch` (otherwise it fails with `libc10.so: cannot open
shared object file`). If `nvcc` and PyTorch disagree on the CUDA version, delete
`<mask2former_root>/mask2former/modeling/pixel_decoder/ops/build` and rebuild with `CUDA_HOME` pointing to CUDA 11.8.

## Dataset preparation

Data live under `data/` by default (`dataset_params.root_dir` in the configs).

### 7-Scenes

1. Download the seven scenes from the
   [7-Scenes website](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) and extract each
   scene's sequences into `data/7-scenes/images/<scene>/`, next to its `TrainSplit.txt` / `TestSplit.txt`.
2. Download the COLMAP SfM reference models of Brachmann et al.
   ([*On the Limits of Pseudo Ground Truth in Visual Camera Re-localisation*](https://github.com/tsattler/visloc_pseudo_gt_limitations),
   ICCV 2021) and place the `sfm_gt` model of each scene at `data/7-scenes/colmap/<scene>/sfm_gt/`.
   The poses, intrinsics and the initial point cloud of the 3DGS map come from these models.

```
data/7-scenes/
├── images/<scene>/
│   ├── TrainSplit.txt, TestSplit.txt
│   └── seq-XX/frame-XXXXXX.color.png ...
└── colmap/<scene>/sfm_gt/{cameras,images,points3D}.bin
```

No further preprocessing is needed.

### Cambridge Landmarks

1. Download the five scenes (`GreatCourt`, `KingsCollege`, `OldHospital`, `ShopFacade`, `StMarysChurch`) from the
   [Cambridge Landmarks project page](https://mi.eng.cam.ac.uk/projects/relocalisation/) and extract them to
   `data/cambridge_landmarks/<scene>/`. Each scene folder contains the sequences, `reconstruction.nvm`,
   `dataset_train.txt` and `dataset_test.txt`.
2. Preprocess the scenes in the preprocessing environment (`sparkloc_det2`), with `PYTHONPATH` set as above:

```bash
python -m dataset_specific.cambridge_landmarks.preprocess_cambridge \
    --data_root data/cambridge_landmarks \
    --mask2former_root <path to Mask2Former checkout> \
    [--mask2former_weights <checkpoint>] [--scene_names ShopFacade KingsCollege]
```

For each scene this

- converts `reconstruction.nvm` into a COLMAP model at `<scene>/colmap/` (`--colmap_only` stops after this step;
  `--overwrite_colmap` replaces an existing model);
- writes the contrast-equalized, undistorted images and the valid-pixel / dynamic-object / sky masks to
  `<scene>/processed/`.

## Training

Every script takes `--config_path` (`configs/seven_scenes/7scenes.json` or
`configs/cambridge_landmarks/cambridge.json`), `--scene_names` (default: all scenes of the dataset) and `--device_id`.
The examples below use Cambridge Landmarks. For 7-Scenes, replace `cambridge_landmarks` / `cambridge` with
`seven_scenes` / `7scenes` in the module and config names.

```bash
CFG=configs/cambridge_landmarks/cambridge.json
```

**1. Train the 3DGS map.** Gaussians with an appearance-conditioned colour decoder are trained from the COLMAP
model. Models are written to `gaussian_models/<dataset>/<scene>/fm_dg/`.

```bash
python -m dataset_specific.cambridge_landmarks.train_gaussians_cambridge --config_path $CFG --scene_names ShopFacade
```

**2. Extract key Gaussians.** This selects the sparse set of key Gaussians that serve as 3D landmarks.

```bash
python -m dataset_specific.cambridge_landmarks.kg_extraction_cambridge --config_path $CFG --scene_names ShopFacade
```

**3. Train the cross-modal matcher.** This trains the key-Gaussian descriptors and the 2D–3D matcher, with the 3DGS map
frozen. The networks are saved under the model folder, in a subfolder named by `localizer_name` in the config. If
step 2 was skipped, the key Gaussians are extracted at the start of this step.

```bash
python -m dataset_specific.cambridge_landmarks.train_2d3d_matching_cambridge --config_path $CFG --scene_names ShopFacade
```

`train_and_eval_coarse_loc_{cambridge,7scenes}` runs step 3 followed by the coarse localization evaluation, and
`seven_scenes.train_full_pipeline_7scenes` runs steps 1–3 for 7-Scenes in one call.

## Localization

**Coarse localization** (2D–3D matching to the key Gaussians, then PnP-RANSAC):

```bash
python -m dataset_specific.cambridge_landmarks.eval_coarse_loc_cambridge --config_path $CFG --scene_names ShopFacade
```

**Pose refinement** of the coarse estimates (render at the coarse pose, then match the query against the rendering).
`--refiner` selects the image matcher: `mast3r` (default) or `dedode` (DeDoDe + LightGlue).

```bash
python -m dataset_specific.cambridge_landmarks.eval_pose_refinement_cambridge --config_path $CFG \
    --scene_names ShopFacade --refiner mast3r
```

The pose refinement reuses the coarse localization results if they exist and runs coarse localization otherwise.
The results are written to `outputs/coarse_loc_2d3d/` and `outputs/pose_refinement/` (set by `--output_root`), in
`<dataset>/<scene>/<localizer_name>/`:

| File | Content |
|---|---|
| `coarse_loc_2d3d_eval.json` | per-query coarse poses and errors, median errors and recalls |
| `pose_refinement_<refiner>_eval.json` | per-query refined poses and errors, median errors and recalls |
| `timing.json` | per-query run time of each stage |
| `visualizations/` | matches and renderings of every `--visualize_every`-th query |

At the end of each run, the median errors and recalls are printed to the terminal. Recall is reported at

| | Coarse localization | Pose refinement |
|---|---|---|
| 7-Scenes | 5 cm / 5° | 2 cm / 2°, 5 cm / 5° |
| Cambridge Landmarks | 5 cm / 5°, 10 cm / 10° | 25 cm / 2° |

### Logging

Each run writes a full log to `logs/<script>_<timestamp>.log` (folder set by `--log_dir`). The terminal shows only
warnings, errors and the run summary.

## License

This code is released for non-commercial research and evaluation use only; see [LICENSE.md](LICENSE.md). Parts derived from
3D Gaussian Splatting, MASt3R/DUSt3R, DINOv2 and STDLoc stay under their own licenses, as listed in LICENSE.md.

## Citation

If you find this work useful, please cite:

```bibtex
@article{kim2026sparkloc,
  title   = {SparKLoc: Sparse Key-Gaussian Matching for 3D Gaussian-Based Visual Localization},
  author  = {Kim, Gyeong Chan and Jang, Youngseok and Heo, Jeonghwa and Kim, H. Jin},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11},
  number  = {11},
  pages   = {13175--13182},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3732909}
}
```
