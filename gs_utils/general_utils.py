#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import sys
from datetime import datetime
import numpy as np
import random
import torchvision.transforms as TT

from typing import Optional, Tuple
from PIL import Image


MAX_IMAGE_SIZE = 1024

def inverse_sigmoid(x):
    return torch.log(x/(1-x))

def determine_image_params(W: int, H: int, Fx: float, Fy: float, Cx: float, Cy: float) -> Tuple[int, int, float, float, float, float]:
    """Downscale an image size and its pinhole intrinsics by an integer factor.

    The factor is the smallest integer that brings the long edge to ``MAX_IMAGE_SIZE``
    or below (1920 -> 960, 1752 -> 876, 1024 -> 1024). Width and height are rounded
    to ints and the intrinsics are scaled by the *realised* per-axis factor, so
    ``Fx / W`` is preserved exactly even when a side is odd.

    Args:
        W, H: Source image size in pixels.
        Fx, Fy, Cx, Cy: Pinhole intrinsics at the source size.

    Returns:
        ``(W_r, H_r, Fx_r, Fy_r, Cx_r, Cy_r)`` with integer ``W_r``/``H_r``.
    """
    long_edge = max(W, H)
    ratio = 1.0
    if long_edge > MAX_IMAGE_SIZE:
        ratio = 1.0 / (long_edge / MAX_IMAGE_SIZE)
    Wr, Hr = int(round(W * ratio)), int(round(H * ratio))
    sx, sy = Wr / W, Hr / H
    return Wr, Hr, Fx * sx, Fy * sy, Cx * sx, Cy * sy


def PILtoTorch(pil_image, resolution : Optional[Tuple[int, int]] = None):
    if pil_image.size != resolution and resolution is not None:
        pil_image = pil_image.resize(resolution)
    np_image = np.asarray(pil_image, dtype=np.float32) / 255.0
    torch_image = torch.from_numpy(np_image)

    if torch_image.ndim == 3:
        return torch_image.permute(2, 0, 1)  # (H, W, C) → (C, H, W)
    else:
        return torch_image.unsqueeze(-1).permute(2, 0, 1)

def read_image(image_path : str, resolution : Optional[Tuple[int, int]] = None, max_size = MAX_IMAGE_SIZE):
    img = Image.open(image_path).convert("RGB")
    w0, h0 = img.size
    w, h = img.size if resolution is None else resolution
    if max(w, h) > max_size:
        scale = max_size / max(h, w)
        h, w = int(h * scale), int(w * scale)
    if w0 != w or h0 != h:
        img = PILtoTorch(img, (w, h))
    else:
        img = PILtoTorch(img)
    return img

def resize_image_tensor(img : torch.Tensor, W : int,  H : int):
    to_pil = TT.ToPILImage()
    pil_img = to_pil(img)
    new_size = (W, H)
    return PILtoTorch(pil_img, new_size).to(img.device)

def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """

    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper

def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty

def strip_symmetric(sym):
    return strip_lowerdiag(sym)

def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L

def safe_state(silent):
    old_f = sys.stdout
    class F:
        def __init__(self, silent):
            self.silent = silent

        def write(self, x):
            if not self.silent:
                if x.endswith("\n"):
                    old_f.write(x.replace("\n", " [{}]\n".format(str(datetime.now().strftime("%d/%m %H:%M:%S")))))
                else:
                    old_f.write(x)

        def flush(self):
            old_f.flush()

    sys.stdout = F(silent)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

def get_iterations(max_iter : int, ratio : float, min_iter : int = 0):
    assert ratio < 1.0 and ratio >= 0.0
    iters = []
    ivl = int((max_iter - min_iter) * ratio)
    iter_ = ivl + min_iter
    while iter_ < max_iter:
        iters.append(iter_)
        iter_ += ivl
    if max_iter not in iters:
        iters.append(max_iter)
    return iters

