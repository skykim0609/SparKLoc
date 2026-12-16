#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

class Ema:
    def __init__(self, decay = 0.6):
        self.decay = decay
        self.n_vals = 0
        self.ema = 0.0

    def addVal(self, val)->float:
        self.n_vals += 1
        if type(val) is torch.Tensor:
            val_ = val.item()
        else:
            val_ = val
        if self.n_vals == 1:
            self.ema = val_
        else:
            self.ema = (1.0 - self.decay) * val_ + self.decay * self.ema
        return self.ema


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def masked_l1_loss(network_output, gt, mask):
    """
    Compute L1 loss only on regions where mask=True.
    
    Args:
        network_output: Predicted image, shape (C, H, W) or (B, C, H, W)
        gt: Ground truth image, shape (C, H, W) or (B, C, H, W)
        mask: Boolean mask, shape (H, W) or (B, H, W), where True indicates valid regions
    Returns:
        Mean L1 loss over masked regions
    """
    diff = torch.abs(network_output - gt)
    
    # Ensure mask has compatible shape for broadcasting
    if mask.dim() == 2:  # (H, W)
        # Add channel dimension: (H, W) -> (1, H, W) or (1, 1, H, W)
        if network_output.dim() == 3:  # (C, H, W)
            mask = mask.unsqueeze(0)  # (1, H, W)
        else:  # (B, C, H, W)
            mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    elif mask.dim() == 3:  # (B, H, W)
        mask = mask.unsqueeze(1)  # (B, 1, H, W)
    
    # Ensure mask is on same device and dtype
    mask = mask.to(diff.device).bool()
    
    # Apply mask and compute mean only over valid regions
    masked_diff = diff * mask
    return masked_diff.mean(dim = 0).sum() / mask.sum().clamp(min=1.0)

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t())  .float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def ssim_map(img1 : torch.Tensor, img2 : torch.Tensor, window_size = 11) -> torch.Tensor:
    channel = img1.size(-3)
    window = create_window(window_size, channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map_ = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map_

def masked_ssim(img1, img2, mask, window_size=11, size_average=True):
    """
    Compute SSIM only on regions where mask=True.
    
    Args:
        img1: First image, shape (C, H, W) 
        img2: Second image, shape (C, H, W) 
        mask: Boolean mask, shape (H, W) or (B, H, W), where True indicates valid regions
        window_size: Size of the SSIM window
        size_average: If True, return scalar; if False, return per-image SSIM
    
    Returns:
        SSIM value averaged over masked regions
    """
    # Compute SSIM map using existing function
    ssim_map_result = ssim_map(img1, img2, window_size) # (3, H, W)
    
    # Prepare mask for broadcasting with SSIM map
    # SSIM map has shape (C, H, W) or (B, C, H, W)
    if mask.dim() == 2:  # (H, W)
        mask = mask.unsqueeze(0)  # (1, H, W)
    
    # Ensure mask is on same device and dtype
    mask = mask.to(ssim_map_result.device).bool()
    
    # Apply mask to SSIM map
    masked_ssim_map = ssim_map_result * mask # (3, H, W)
    
    if size_average:
        # Average over all dimensions, weighted by mask
        return masked_ssim_map.mean(dim = 0).sum() / mask.sum().clamp(min=1.0)
    else:
        # Average over channel and spatial dimensions, weighted by mask
        # For (B, C, H, W), average over C, H, W
        return masked_ssim_map.mean(dim = 0).sum() / mask.sum().clamp(min=1.0)

