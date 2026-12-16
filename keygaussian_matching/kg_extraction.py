from keygaussian_matching.salient_point_detection import dilated_gradient_map
from gaussian_renderer import render_gaussians, render_args_no_l_post
from arguments import LocalizationParams, PipelineParams

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import random
from scene.cameras import Camera
from scene import GaussianModel
from typing import List
from tqdm.auto import tqdm

from copy import copy

from fgs_loc_utils.gaussian_utils import project_gaussians, evaluate_depth_error
from fgs_loc_utils.geometry_utils import evaluate_in_frustum_points

class KeyGaussianExtraction:
    def __init__(self, loc_params : LocalizationParams, pipe : PipelineParams, gaussians : GaussianModel, bg : torch.Tensor):
        self.loc_params = loc_params
        self.clahe = None
        if self.loc_params.clahe_clip_limit > 0:
            self.clahe = cv2.createCLAHE(clipLimit=self.loc_params.clahe_clip_limit, tileGridSize=(8, 8))
        self.gaussians = gaussians
        self.opacity_mask = (self.gaussians.get_opacity > self.loc_params.kg_opacity_thr).squeeze()
        self.high_opaque_idxs = torch.where(self.opacity_mask)[0]
        self.render_args_l0 = [pipe, bg, *render_args_no_l_post]
        self.med_depth = None

        # Tensor-based score tracking (indexed by absolute Gaussian index)
        device = self.gaussians.get_xyz.device
        N = self.gaussians.N
        self.gs_total_scores = torch.zeros(N, device=device, dtype=torch.float32)
        self.gs_counts = torch.zeros(N, device=device, dtype=torch.float32)
        self.gs_inv_depth_sum = torch.zeros(N, device=device, dtype=torch.float32)  # for per-Gaussian harmonic mean depth
        self.gs_inv_mindepth = torch.zeros(N, device=device, dtype=torch.float32)
        
    @property
    def num_evaluated(self):
        """Number of unique Gaussians that have been scored at least once."""
        return int((self.gs_counts > 0).sum().item())

    def evaluate_med_depth(self, cams : List[Camera], downsample_by : float = 8.0):
        med_depths = []
        pbar = tqdm(cams, desc = "Evaluating med depth")
        for i, cam in enumerate(cams):
            cam_down = copy(cam)
            cam_down.modify_resolution(1.0 / downsample_by)
            render_pkg= render_gaussians(cam_down, self.gaussians, *self.render_args_l0)
            alpha, depth = F.softplus(render_pkg['alpha'], beta = 20.0), render_pkg['depth']
            depth_map = (depth / alpha).squeeze()
            if cam.has_mask():
                mask = cam.mask.to(depth_map.device)
                if len(mask.shape) == 3:
                    mask = torch.all(mask, dim=0)
                mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0), size=(depth_map.shape[0], depth_map.shape[1]), mode='nearest').squeeze() > 0.5 # (H, W)
                depth_map = depth_map[mask]
            med_depths.append(depth_map.median().item())
            if (i + 1) % 10 == 0:
                pbar.set_postfix_str(f"Med depth: {np.median(med_depths):.2f}")
                pbar.update(10)
        self.med_depth = np.median(med_depths)

    def candidate_selection(self, cam : Camera, uvs : torch.Tensor, zs : torch.Tensor, depth_map : torch.Tensor, 
                            grad_map : torch.Tensor):
        # Leave only in-frustum, high opacity Gaussians
        in_frustum_mask = evaluate_in_frustum_points(uvs, zs, cam.image_height, cam.image_width) 
        
        # Indices of visible gaussians in the high_opaque subset
        in_frustum_indices = torch.nonzero(in_frustum_mask).flatten()
        uvs_in = uvs[in_frustum_mask]
        zs_in = zs[in_frustum_mask]

        if uvs_in.shape[0] == 0: # Nobody survived.
             return (torch.empty(0, dtype=torch.long, device=uvs.device), torch.empty(0, device=uvs.device),
                     torch.empty(0, device=uvs.device), torch.empty(0, 2, device=uvs.device),
                     torch.empty(0, device=uvs.device))

        # Normalize coordinates for grid_sample, only for visible Gaussians.
        # grid_sample expects (x, y) in [-1, 1]
        H, W = cam.image_height, cam.image_width
        u_norm = (uvs_in[:, 0] / (W - 1)) * 2 - 1
        v_norm = (uvs_in[:, 1] / (H - 1)) * 2 - 1
        grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(1) # (1, 1, N_vis, 2)
        
        # Sample gradient map
        sampled_grad = F.grid_sample(grad_map.unsqueeze(0).unsqueeze(0), grid, align_corners=True).view(-1)


        # Depth difference
        depth_diff = evaluate_depth_error(depth_map, zs_in, self.med_depth, grid, use_inv_depth = self.loc_params.use_inv_depth)
        depth_mask = depth_diff < self.loc_params.kg_surface_depth_thr

        # Valid mask from camera (if exists)
        valid_mask = torch.ones_like(depth_mask, dtype=torch.bool)
        if cam.has_mask():
            mask = cam.mask.to(depth_map.device)
            if len(mask.shape) == 3:
                mask = torch.all(mask, dim=0)
            sampled_mask = F.grid_sample(mask.float().unsqueeze(0).unsqueeze(0), grid, align_corners=True).view(-1)
            valid_mask = sampled_mask > 0.5

        # Combined mask
        final_mask = depth_mask & valid_mask

        # Retrieve original Gaussian indices
        selected_indices_in_opaque = in_frustum_indices[final_mask]
        gs_idxs = self.high_opaque_idxs[selected_indices_in_opaque]
        return gs_idxs, depth_diff[final_mask], sampled_grad[final_mask], uvs_in[final_mask], zs_in[final_mask]

    @torch.no_grad()
    def eval_single_viewpoint(self, cam : Camera, update = True):
        # Leave only in-frustum, high opacity Gaussians
        uvs, zs = project_gaussians(self.gaussians, cam, self.opacity_mask)
    
        # prepare rendered attrs
        render_pkg = render_gaussians(cam, self.gaussians, *self.render_args_l0)
        alpha, depth = F.softplus(render_pkg['alpha'], beta = 20.0), render_pkg['depth']
        depth_map = (depth / alpha).squeeze() # (H, W) depthmap
        
        # Gradient map
        rendered_img_l0 = render_pkg['render'].clamp(0.0, 1.0)
        grad_map = dilated_gradient_map(rendered_img_l0, 2, 5, 3, self.clahe) # (H, W)
        
        candidate_gs_idxs, depth_diff_at, grad_at, uvs_at, zs_at = self.candidate_selection(cam, uvs, zs, depth_map, grad_map)

        # Now, scoring
        if candidate_gs_idxs.numel() == 0:
            return (torch.empty(0, dtype=torch.long, device=uvs.device),
                    torch.empty(0, device=uvs.device))

        scores = self.compute_score(depth_diff_at, grad_at)
        if update:
            self.gs_total_scores.index_add_(0, candidate_gs_idxs, scores)
            self.gs_counts.index_add_(0, candidate_gs_idxs, torch.ones(candidate_gs_idxs.shape[0], device=candidate_gs_idxs.device, dtype=self.gs_counts.dtype))
            # Accumulate inverse depths for per-Gaussian harmonic mean depth
            inv_depths = 1.0 / zs_at.clamp(min=1e-6)
            self.gs_inv_depth_sum.index_add_(0, candidate_gs_idxs, inv_depths * 1.25)
            self.gs_inv_mindepth[candidate_gs_idxs] = torch.max(self.gs_inv_mindepth[candidate_gs_idxs], inv_depths)
        return candidate_gs_idxs, scores

    def compute_score(self, depth_diff_at : torch.Tensor, grad_at : torch.Tensor) -> torch.Tensor:
        """Per-candidate key-Gaussian score for one view: saliency x surface consistency.

        Args:
            depth_diff_at: (M,) depth error of each candidate against the rendered depth.
            grad_at: (M,) dilated image-gradient magnitude at each candidate's projection.

        Returns:
            (M,) scores in [0, 1].
        """
        s_d = torch.clamp_min(1.0 - torch.pow(depth_diff_at / self.loc_params.kg_surface_depth_thr, 2), 0.0)
        s_g = torch.clamp(grad_at - self.loc_params.kg_grad_thr, 0.0, 1.0)
        return s_g * s_d

    @torch.no_grad()
    def perform_3d_nms(self):
        """
        Greedy 3D NMS with true radius enforcement.

        Iterates candidates in descending score order. Each selected point
        suppresses all remaining candidates within nms_radius, guaranteeing
        that no two selected points are closer than nms_radius.

        Runs on CPU (numpy) to avoid per-iteration GPU synchronisation overhead.
        Memory: O(N) — no pre-computed edge list.
        """
        device = self.gs_total_scores.device

        # Gather all Gaussians that have been observed at least once
        observed_mask = self.gs_counts > 0
        if observed_mask.sum() == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        candidate_idxs = torch.where(observed_mask)[0]  # absolute Gaussian indices
        avg_scores = self.gs_total_scores[candidate_idxs] / self.gs_counts[candidate_idxs]
        xyzs = self.gaussians.get_xyz[candidate_idxs].detach()

        # Filter by score threshold
        score_mask = avg_scores > self.loc_params.kg_score_thr
        if score_mask.sum() == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        avg_scores = avg_scores[score_mask]
        xyzs = xyzs[score_mask]
        candidate_idxs = candidate_idxs[score_mask]

        # Sort by score descending (highest first)
        sorted_order = torch.argsort(avg_scores, descending=True)

        # Per-Gaussian harmonic mean depth: H = count / sum(1/depth)
        inv_depth_sums = self.gs_inv_depth_sum[candidate_idxs]
        counts = self.gs_counts[candidate_idxs]
        harmonic_mean_depths = counts / inv_depth_sums.clamp(min=1e-8)

        # Per-Gaussian NMS radius in world coordinates (proportional to harmonic mean depth)
        nms_radii = self.loc_params.kg_nms_radius * harmonic_mean_depths


        # Move to CPU/numpy for the greedy loop (avoids GPU sync per iteration)
        sorted_xyzs = xyzs[sorted_order].cpu().numpy()  # (N, 3)
        sorted_nms_radii = nms_radii[sorted_order].cpu().numpy()  # (N,)
        N = sorted_xyzs.shape[0]

        alive = np.ones(N, dtype=bool)
        selected = []

        for i in range(N):
            if not alive[i]:
                continue
            selected.append(i)
            if len(selected) >= self.loc_params.max_key_gaussians:
                break
            # Suppress all alive points after i within the max of the two radii
            future_alive_idx = np.where(alive[i + 1:])[0] + (i + 1)
            if future_alive_idx.shape[0] == 0:
                break
            diff = sorted_xyzs[future_alive_idx] - sorted_xyzs[i]
            sq_dists = (diff * diff).sum(axis=1)
            # Use the larger radius of the pair (selected point vs. candidate)
            nms_r_sq = np.maximum(sorted_nms_radii[i], sorted_nms_radii[future_alive_idx]) ** 2
            alive[future_alive_idx[sq_dists < nms_r_sq]] = False

        # Map back to original Gaussian indices
        selected_in_sorted = sorted_order[selected]
        selected_gs_idxs = candidate_idxs[selected_in_sorted]
        return selected_gs_idxs


@torch.no_grad()
def extract_key_gaussians(kg_extractor : KeyGaussianExtraction, train_cams : List[Camera], max_cams : int):
    if len(train_cams) > max_cams and max_cams > 0:
        sample_train_cams = random.sample(train_cams, max_cams)
    else:
        sample_train_cams = train_cams
    pbar = tqdm(range(len(sample_train_cams)), desc = "Evaluating Gaussians")

    for i, cam in enumerate(sample_train_cams):
        with torch.no_grad():
            candidate_gs_idxs, scores = kg_extractor.eval_single_viewpoint(cam, update = True)
        if (i + 1) %5 == 0:
            avg_score = scores.mean().item() if scores.numel() > 0 else 0.0
            postfix = {"cam" : cam.image_name, "# this view" : candidate_gs_idxs.shape[0], "avg_score" : avg_score, "# total eval" : kg_extractor.  num_evaluated}
            pbar.set_postfix_str(postfix)
            pbar.update(5)
            torch.cuda.empty_cache()
    pbar.close()
    key_gs_idxs = kg_extractor.perform_3d_nms()
    return key_gs_idxs