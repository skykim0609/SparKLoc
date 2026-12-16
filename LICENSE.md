SparkLoc License
================

Copyright (C) 2026 skykim0609 (skykim0609@gmail.com). All rights reserved.

This license is modelled on the Gaussian-Splatting License of Inria and MPII
(see `LICENSE_INRIA.md`).

The *Licensor*'s goal is to allow the research community to use, test and evaluate
the *Software*.

## 1.  Definitions

*Licensee* means any person or entity that uses the *Software* and distributes
its *Work*.

*Licensor* means the owner of the *Software*, i.e. skykim0609 (skykim0609@gmail.com).

*Software* means the original work of authorship made available under this
License, i.e. the SparkLoc source code in this repository, excluding the
third-party components listed in Section 6.

*Work* means the *Software* and any additions to or derivative works of the
*Software* that are made available under this License.


## 2.  Purpose
This license is intended to define the rights granted to the *Licensee* by
the *Licensor* under the *Software*.

## 3.  Rights granted

For the above reasons the *Licensor* has decided to distribute the *Software*.
The *Licensor* grants non-exclusive rights to use the *Software* for research purposes
to research users (both academic and industrial), free of charge, without right
to sublicense. The *Software* may be used "non-commercially", i.e., for research
and/or evaluation purposes only.

Subject to the terms and conditions of this License, you are granted a
non-exclusive, royalty-free, license to reproduce, prepare derivative works of,
publicly display, publicly perform and distribute its *Work* and any resulting
derivative works in any form.

## 4.  Limitations

**4.1 Redistribution.** You may reproduce or distribute the *Work* only if (a) you do
so under this License, (b) you include a complete copy of this License with
your distribution, and (c) you retain without modification any copyright,
patent, trademark, or attribution notices that are present in the *Work*.

**4.2 Derivative Works.** You may specify that additional or different terms apply
to the use, reproduction, and distribution of your derivative works of the *Work*
("Your Terms") only if (a) Your Terms provide that the use limitation in
Section 3 applies to your derivative works, and (b) you identify the specific
derivative works that are subject to Your Terms. Notwithstanding Your Terms,
this License (including the redistribution requirements in Section 4.1) will
continue to apply to the *Work* itself.

**4.3** Any other use without prior consent of the *Licensor* is prohibited. Research
users explicitly acknowledge having received from the *Licensor* all information
allowing to appreciate the adequacy between the *Software* and their needs and
to undertake all necessary precautions for its execution and use.

**4.4** In case of using the *Software* for a publication or other results obtained
through the use of the *Software*, users are strongly encouraged to cite the
corresponding publication as explained in the documentation of the *Software*.

## 5.  Disclaimer

THE USER CANNOT USE, EXPLOIT OR DISTRIBUTE THE *SOFTWARE* FOR COMMERCIAL PURPOSES
WITHOUT PRIOR AND EXPLICIT CONSENT OF THE *LICENSOR*. CONTACT THE *LICENSOR*
(skykim0609@gmail.com) FOR ANY OTHER USE. THIS *SOFTWARE* IS PROVIDED "AS IS"
WITHOUT ANY WARRANTIES OF ANY NATURE AND ANY EXPRESS OR IMPLIED WARRANTIES, WITH
REGARDS TO COMMERCIAL USE, PROFESSIONAL USE, LEGAL OR NOT, OR OTHER, OR
COMMERCIALISATION OR ADAPTATION. UNLESS EXPLICITLY PROVIDED BY LAW, IN NO EVENT
SHALL THE *LICENSOR* BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES, LOSS OF USE, DATA, OR PROFITS OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING FROM, OUT OF
OR IN CONNECTION WITH THE *SOFTWARE* OR THE USE OR OTHER DEALINGS IN THE *SOFTWARE*.

## 6.  Third-party components

The following parts of this repository are not covered by this License. Each stays
under the license of its original authors, as listed below. Where a file header
refers to "the LICENSE.md file", it refers to the license named for that file here.

### 6.1 Gaussian-Splatting (Inria and MPII) — Gaussian-Splatting License, see `LICENSE_INRIA.md`

Files derived from gaussian-splatting (https://github.com/graphdeco-inria/gaussian-splatting),
Copyright (C) 2023, Inria, GRAPHDECO research group:

* `arguments/__init__.py`
* `gaussian_renderer/render_feat.py`
* `gs_utils/camera_utils.py`, `gs_utils/general_utils.py`, `gs_utils/graphics_utils.py`,
  `gs_utils/image_utils.py`, `gs_utils/loss_utils.py`, `gs_utils/system_utils.py`
* `scene/cameras.py`, `scene/colmap_loader.py`, `scene/dataset_readers.py`,
  `scene/gaussian_model.py`, `scene/scene.py`
* `training/train_gaussians.py`
* `third_party/simple-knn/` (its own copy of the license: `third_party/simple-knn/LICENSE.md`)
* `third_party/diff-gauss/` (git submodule, a derivative of the Gaussian-Splatting
  rasterizer; license in `third_party/diff-gauss/LICENSE.md`)

Modifications made to these files in this repository are distributed under the same
Gaussian-Splatting License.

The SSIM implementation in `gs_utils/loss_utils.py` is based on pytorch-ssim
(https://github.com/Po-Hsun-Su/pytorch-ssim), Copyright Evan Su, 2017, MIT License.

### 6.2 DUSt3R / MASt3R (Naver Corporation) — CC BY-NC-SA 4.0

* `third_party/mast3r/` (git submodule; license in `third_party/mast3r/LICENSE`).
* `localization/pose_refinement/mast3r_utils.py`, which contains code copied from DUSt3R.

DUSt3R / MASt3R, Copyright (C) 2024-present Naver Corporation, is licensed under the
Creative Commons Attribution-NonCommercial-ShareAlike 4.0 license:
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

### 6.3 DINOv2 (Meta Platforms, Inc.) — Apache License 2.0

* `fm_models/dinov2/` — vendored DINOv2 model code (https://github.com/facebookresearch/dinov2),
  Copyright (c) Meta Platforms, Inc. and affiliates. License in `fm_models/dinov2/LICENSE`.

### 6.4 STDLoc (ZJU3DV) — MIT License

* `dataset_specific/cambridge_landmarks/nvm_to_colmap.py` follows the NVM-to-COLMAP conversion of
  STDLoc (https://github.com/zju3dv/STDLoc, `datasets/colmap_from_nvm.py`).

  MIT License, Copyright (c) 2025 ZJU3DV

  Permission is hereby granted, free of charge, to any person obtaining a copy of this software
  and associated documentation files (the "Software"), to deal in the Software without
  restriction, including without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
  Software is furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all copies or
  substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
  BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
  NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
  DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### 6.5 Dependencies installed separately

tiny-cuda-nn (BSD 3-Clause), Mask2Former (MIT), detectron2 (Apache 2.0), kornia (Apache 2.0) with
DeDoDe (MIT) and LightGlue (Apache 2.0), and the model checkpoints (DINOv2, MASt3R, DeDoDe, LightGlue)
are not distributed with this repository; they are used under their own licenses.
