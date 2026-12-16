import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scene.scene import Scene

import poselib
from copy import copy
from typing import Optional, Tuple

from scene.cameras import Camera

from fgs_loc_utils.geometry_utils import quat_to_rotmat, DepthUnprojector, get_Twc
from gs_utils.graphics_utils import make_uv_patches

from arguments import EncDecParams, LocalizationParams
from fgs_loc_utils.fm_model_utils import make_transform
from gaussian_renderer import render_gaussians
from localization.evaluation.timing_utils import Profiler

def estimate_pose_pnp_2d3d(
    uvs_2d: torch.Tensor,
    xyzs_3d: torch.Tensor,
    key_idxs : torch.Tensor,
    cam: Camera,
    scores: Optional[torch.Tensor] = None,
    reprojection_error_thr: float = 12.0,
    max_correspondences: Optional[int] = None,
):
    """
    Estimate camera pose from aligned 2D-3D correspondences.
    - Prioritize higher-score matches by sorting them in descending order.
    - Optionally keep only top-k matches via max_correspondences.
    - Allow overriding PoseLib RANSAC settings via ransac_options.
    Note: score-threshold pre-filtering is expected to be done by the caller.
    """
    if not (uvs_2d.shape[0] == xyzs_3d.shape[0] == scores.shape[0]):
        raise ValueError("uvs_2d, xyzs_3d, and scores must have the same number of rows.")
    progressive_sampling = False
    if scores is not None:
        progressive_sampling = True

        order = torch.argsort(scores, descending=True)
        if max_correspondences is not None:
            if max_correspondences <= 0:
                raise ValueError("max_correspondences must be > 0 when provided.")
            order = order[:max_correspondences]

        uvs_2d = uvs_2d[order]
        xyzs_3d = xyzs_3d[order]
        key_idxs = key_idxs[order]
    else:
        scores = torch.ones(uvs_2d.shape[0], device = uvs_2d.device)

    if uvs_2d.shape[0] < 4:
        return None

    uvs_2d = uvs_2d.cpu().numpy().astype(np.float64)
    xyzs_3d = xyzs_3d.cpu().numpy().astype(np.float64)
    poselib_cam = {'model' : 'PINHOLE', 'width' : cam.image_width, 'height' : cam.image_height, 'params' : [cam.Fx, cam.Fy, cam.Cx, cam.Cy]}
    max_iterations = 100000
    ransac_options = {
        'max_iterations' : max_iterations,
        'min_iterations' : 500,
        'max_reproj_error' : reprojection_error_thr,
        'success_prob' : 0.999,
        'progressive_sampling' : progressive_sampling,
        'max_prosac_iterations' : max_iterations
    }
    pose, info = poselib.estimate_absolute_pose(uvs_2d, xyzs_3d, poselib_cam, ransac_options)
    Tcw_est = torch.eye(4).to(uvs_2d.device)
    info['key_idxs'] = key_idxs.cpu().numpy().astype(np.int32)
    info['inlier_key_idxs'] = key_idxs[info['inliers']].cpu().numpy().astype(np.int32)
    info['inlier_2d_pts'] = uvs_2d[info['inliers']]
    if np.isnan(pose.q).any() or np.isnan(pose.t).any():
        return Tcw_est, info
    Rotmat = quat_to_rotmat(pose.q)
    Tcw_est[:3, :3] = torch.from_numpy(Rotmat).to(uvs_2d.device)
    Tcw_est[:3, 3] = torch.from_numpy(pose.t.copy()).to(uvs_2d.device)
    return Tcw_est, info

from dataclasses import dataclass

class CoarsePoseEstimator:
    @dataclass
    class Result:
        Tcw_est : torch.Tensor
        match_q_idxs : torch.Tensor
        match_r_idxs : torch.Tensor
        inlier_r_idxs : torch.Tensor
        F_q_attn : torch.Tensor

    def __init__(self, scene : Scene, encdec_params : EncDecParams, loc_params: LocalizationParams):
        self.scene = scene
        self.device = self.scene.device
        self.coarse_2d_decoder = scene.coarse_2d_optimizer.network
        self.sparse_3d_feature_field = scene.sparse_3d_optimizer.network
        self.attn_matcher = scene.attn_matcher_optimizer.network
        self.dino_collector = scene.dino_feature_collector
        self.encdec_params = encdec_params
        self.loc_params = loc_params
        self.key_gs_idxs = self.sparse_3d_feature_field.key_gs_idxs
        self.X3d_key = scene.gaussians.get_xyz[self.key_gs_idxs].detach()
        self.F_3d = self.sparse_3d_feature_field.forward(self.X3d_key)
        rep_cam = scene.getTestCameras()[0]
        rep_H = rep_cam.image_height * encdec_params.upsample_input_by
        rep_W = rep_cam.image_width * encdec_params.upsample_input_by
        patch_size = self.dino_collector.vit_model.patch_size
        self.input_transform = make_transform(rep_H, rep_W, patch_size =  patch_size)
        self.depth_unprojector = DepthUnprojector(self.device)
        # Optional profiler for latency measurement. Disabled by default so the
        # standard localization path is unaffected. `_phase` tags the component
        # (e.g. 't1a'/'t1b') that nested RANSAC timing is attributed to.
        self.profiler = Profiler(enabled=False)
        self._phase = None
        # Reduced-precision inference applies to the networks only (DINO, 2D decoder, matcher attention).
        # Rendering, depth unprojection, projections, PnP and the similarity logits stay in fp32.
        assert loc_params.inference_dtype in ("fp32", "fp16"), f"Unknown inference_dtype: {loc_params.inference_dtype}"
        self.use_fp16 = loc_params.inference_dtype == "fp16"

    def _net_autocast(self):
        """Autocast context for the network forward passes (a no-op for fp32 inference)."""
        return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_fp16)

    def _empty_result(self, F_q_attn : torch.Tensor) -> 'CoarsePoseEstimator.Result':
        """Return a default Result with identity pose and empty match/inlier tensors."""
        empty = torch.empty(0, dtype=torch.long, device=self.device)
        return CoarsePoseEstimator.Result(
            Tcw_est=torch.eye(4, device=self.device),
            match_q_idxs=empty,
            match_r_idxs=empty.clone(),
            inlier_r_idxs=empty.clone(),
            F_q_attn=F_q_attn,
        )

    def estimate_pose_from_matching_result(self, matching_result : dict, uv_patches : torch.Tensor, X3d : torch.Tensor, cam : Camera,
                                            ref_valid_mask : Optional[torch.Tensor] = None, inlier_thr : float = None, score_thr : float = None)->Optional[Tuple]:
        """
        Estimate Camera pose from matching result
        Args:
            matching_result  : dict containing 'mutual_matches', 'match_scores'
            uv_patches       : (N_patches, 2) 2D pixel coordinates of all query patches
            X3d              : (N_patches, 3) 3D world coordinates of all reference patches
            cam              : query camera instance
            ref_valid_mask   : optional (N_patches,) bool tensor; when provided, matches
                               whose reference patch is marked False (invalid depth or low
                               alpha) are discarded before PnP.
        """
        mutual_matches = matching_result['mutual_matches']  # list of (b, q_idx, r_idx)

        if len(mutual_matches) == 0:
            return None

        with self.profiler.gpu(self._phase):
            match_q_idxs = torch.tensor([n for _, n, _ in mutual_matches], device=self.device)
            match_r_idxs = torch.tensor([m for _, _, m in mutual_matches], device=self.device)

            # Confidence scores for the matched 2D patches  (N_matches,)
            match_scores = matching_result['match_scores']          # (1, N_patches)
            match_scores_matched = match_scores[0][match_q_idxs]

            score_thr = self.loc_params.coarse_score_thr if score_thr is None else score_thr
            valid_mask = match_scores_matched >= score_thr

            # Filter out matches whose reference patch has invalid depth or insufficient alpha
            if ref_valid_mask is not None:
                valid_mask = valid_mask & ref_valid_mask[match_r_idxs]

        if not torch.any(valid_mask):
            return None

        with self.profiler.gpu(self._phase):
            match_q_idxs = match_q_idxs[valid_mask]
            match_r_idxs = match_r_idxs[valid_mask]
            match_scores_matched = match_scores_matched[valid_mask]

            uvs_2d = uv_patches[match_q_idxs]
            X3d_matched = X3d[match_r_idxs]

        reproj_error_thr = self.loc_params.coarse_inlier_thr if inlier_thr is None else inlier_thr
        # RANSAC PnP runs on the CPU (poselib): time it with time.time().
        with self.profiler.cpu(self._phase):
            pnp_result = estimate_pose_pnp_2d3d(
                uvs_2d, X3d_matched, match_r_idxs, cam, scores=match_scores_matched, reprojection_error_thr=reproj_error_thr)
        if pnp_result is None:
            return None
        Tcw_est, info = pnp_result
        inlier_r_idxs = torch.tensor(info['inlier_key_idxs'], device=self.device)
        return Tcw_est, match_q_idxs, match_r_idxs, inlier_r_idxs

    @torch.no_grad()
    def pose_estimation_2d3d(self, cam : Camera) -> 'CoarsePoseEstimator.Result':
        """
        Estimate camera pose for a single query camera.

        Pipeline:
            1. Extract DINOv2 features from the query image.
            2. Decode into the 2D descriptor space via coarse_2d_decoder.
            3. Encode key-Gaussian 3D positions into the 3D descriptor space.
            4. Perform mutual nearest-neighbor (MNN) matching.
            5. Pre-filter matches below coarse_score_thr.
            6. Recover 2D pixel / 3D world correspondences.
            7. Estimate pose with PnP-RANSAC (estimate_pose_pnp_2d3d).

        Args:
            cam:  Query Camera object.

        Returns:
            CoarsePoseEstimator.Result. On failure (too few matches / PnP divergence),
            Tcw_est is identity and match/inlier index tensors are empty.
        """
        self._phase = 't1a'
        gt_image = cam.original_image.to(self.device)
        H, W = cam.image_height, cam.image_width

        ds = self.encdec_params.downsample_rate
        Hout = H // ds
        Wout = W // ds

        # Patch-center UV grid in the original image resolution (N_patches, 2)
        uvs_patches = make_uv_patches(H, W, u_rate=ds).to(self.device)

        # ------------------------------------------------------------------
        # 1-3. DINOv2 feature extraction, 2D descriptor decode, and matcher
        #      inference (self + cross attention). All GPU work.
        # ------------------------------------------------------------------
        with self.profiler.gpu('t1a'), self._net_autocast():
            imgs_tf = self.input_transform(gt_image.unsqueeze(0))          # (1, C, H', W')
            feats = self.dino_collector.forward(imgs_tf)                # fused DINO layers, each (1, D_dino, h, w)
            F_2d = self.coarse_2d_decoder.forward(feats, (Hout, Wout), 'bnd')
            prediction_dict = self.attn_matcher.predict(F_2d, self.F_3d, grid_hw=(Hout, Wout))  # logits are fp32 by construction
        softmax_logits = prediction_dict['softmax_logits']
        F_q_attn = prediction_dict['F_2d_attn']

        # ------------------------------------------------------------------
        # 4. Mutual nearest-neighbor matching (contains a per-patch Python loop
        #    with .item() syncs -> effectively CPU-bound, timed with time.time)
        # ------------------------------------------------------------------
        with self.profiler.cpu('t1a'):
            matching_result = self.attn_matcher.perform_mnn_matching(softmax_logits)
        pose_estimation_result = self.estimate_pose_from_matching_result(matching_result, uvs_patches, self.X3d_key, cam, score_thr = 0.0)
        if pose_estimation_result is None:
            return self._empty_result(F_q_attn)
        else:
            Tcw_est, match_q_idxs, match_r_idxs, inlier_r_idxs = pose_estimation_result
            return CoarsePoseEstimator.Result(
                Tcw_est=Tcw_est,
                match_q_idxs=match_q_idxs,
                match_r_idxs=match_r_idxs,
                inlier_r_idxs=inlier_r_idxs,
                F_q_attn=F_q_attn,
            )

    @torch.no_grad()
    def pose_estimation_2d2d(self, cam : Camera, result : 'CoarsePoseEstimator.Result', render_args_l0 : list):
        self._phase = 't1b'
        cam_r = copy(cam)
        Rcw_est_T = result.Tcw_est[:3, :3].T.cpu().numpy()
        tcw_est = result.Tcw_est[:3, 3].cpu().numpy()
        cam_r.modify_transforms(Rcw_est_T, tcw_est)
        H, W = cam.image_height, cam.image_width
        ds = self.encdec_params.downsample_rate
        Hout = H // ds
        Wout = W // ds
        # GPU section: render at the estimated pose, encode the render features through the
        # matcher's attention stack, depth unprojection, and similarity computation.
        with self.profiler.gpu('t1b'):
            render_pkg = render_gaussians(cam_r, self.scene.gaussians, *render_args_l0)
            render_img_r, alpha, depth = torch.clamp(render_pkg['render'], 0.0, 1.0), render_pkg['alpha'], render_pkg['depth']
            depth_map = (depth / F.softplus(alpha, beta = 20.0)).squeeze()
            assert render_img_r.shape[-1] == self.encdec_params.W_default
            with self._net_autocast():
                imgs_tf = self.input_transform(render_img_r.unsqueeze(0))
                feats_r = self.dino_collector.forward(imgs_tf)              # fused DINO layers, each (1, D_dino, h, w)
                F_2d_r = self.coarse_2d_decoder.forward(feats_r, (Hout, Wout), 'bnd')
                F_r_attn, _ = self.attn_matcher.contextualize(F_2d_r, self.F_3d, grid_hw=(Hout, Wout))
            # Similarity between query and render features in fp32 (see AttentionMatcher2D3D.predict).
            F_r_attn = F.normalize(F_r_attn.float(), dim = -1)
            F_q_attn = F.normalize(result.F_q_attn.float(), dim = -1)
            uvs_patches = make_uv_patches(H, W, u_rate=ds).to(self.device)
            X3d, depth_valid_mask = self.depth_unprojector.depth_to_pointcloud(depth_map, cam.K, get_Twc(cam_r), pixel_align = True, min_depth = self.loc_params.coarse_depth_thr)
            X3d_patches = X3d[uvs_patches[:, 1].int(), uvs_patches[:, 0].int()]

            # Build a per-patch validity mask combining depth validity and alpha coverage.
            # alpha_mask: pixels where accumulated alpha meets the minimum threshold.
            alpha_mask = (F.softplus(alpha, beta=20.0).squeeze() >= self.loc_params.coarse_alpha_thr)
            combined_mask = depth_valid_mask & alpha_mask                        # (H, W) bool
            patch_valid_mask = combined_mask[uvs_patches[:, 1].int(), uvs_patches[:, 0].int()]  # (N_patches,) bool

            softmax_logits = torch.einsum('bnk,bmk->bnm', F_q_attn, F_r_attn)
        # CPU section: mutual nearest-neighbor matching (Python loop with syncs).
        with self.profiler.cpu('t1b'):
            matching_result = self.attn_matcher.perform_mnn_matching(softmax_logits)
        est_result = self.estimate_pose_from_matching_result(matching_result, uvs_patches, X3d_patches, cam,
                                                             ref_valid_mask=patch_valid_mask)
        if est_result is None:
            return self._empty_result(result.F_q_attn)
        else:
            Tcw_est, match_q_idxs, match_r_idxs, inlier_r_idxs = est_result
            return CoarsePoseEstimator.Result(
                Tcw_est=Tcw_est,
                match_q_idxs=match_q_idxs,
                match_r_idxs=match_r_idxs,
                inlier_r_idxs=inlier_r_idxs,
                F_q_attn=result.F_q_attn,
            )

    @torch.no_grad()
    def estimate_pose(self, cam, render_args_l0 : list)->list[Result]:
        pose_est_results = []
        n_2d_loc_iterations = self.loc_params.coarse_2d_loc_iterations
        if cam.image_width != self.encdec_params.W_default:
            ratio = self.encdec_params.W_default / cam.image_width
            cam.modify_resolution(ratio)
        result_2d3d = self.pose_estimation_2d3d(cam)
        pose_est_results.append(result_2d3d)
        sky_mask = None
        
        if cam.has_mask():
            mask = cam.mask
            if mask.shape[0] == 3: # Outdoor
                sky_mask = torch.logical_not(mask[1])
        if sky_mask is not None:
            input_img = cam.original_image
            bg = render_args_l0[1].unsqueeze(-1).to(input_img.device)
            input_img[:, sky_mask] = bg
            cam._original_image = input_img
        for i in range(n_2d_loc_iterations):
            result_2d2d = self.pose_estimation_2d2d(cam, pose_est_results[-1], render_args_l0)
            pose_est_results.append(result_2d2d)
        return pose_est_results

    @torch.no_grad()
    def make_splitted_pose_estimation_image(self, cam: Camera, render_args_l0: list, Tcw_est : torch.Tensor) -> np.ndarray:
        """
        Create a diagonal split image that visually compares ground truth vs. estimated pose:
          - Lower-left  triangle : ground-truth image  (cam.original_image)
          - Upper-right triangle : image rendered from the estimated pose

        The two halves are separated by a thin white diagonal line.

        Args:
            cam             : query Camera object (provides GT image and intrinsics).
            render_args_l0  : positional args forwarded to render_gaussians.
            Tcw_est : estimated camera pose

        Returns:
            canvas (np.ndarray, float32, H×W×3, range [0, 1])
        """
        H, W = cam.image_height, cam.image_width

        # ── Render the scene from the estimated camera pose ───────────────────
        cam_r = copy(cam)
        Rcw_est_T = Tcw_est[:3, :3].T.cpu().numpy()
        tcw_est   = Tcw_est[:3, 3].cpu().numpy()
        cam_r.modify_transforms(Rcw_est_T, tcw_est)
        render_pkg  = render_gaussians(cam_r, self.scene.gaussians, *render_args_l0)
        render_img  = render_pkg['render']                                     # (3, H, W)

        # ── Convert both images to HWC float32 numpy arrays ──────────────────
        gt_np       = cam.original_image.permute(1, 2, 0).cpu().numpy()       # (H, W, 3)
        rendered_np = render_img.permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()  # (H, W, 3)

        # ── Build diagonal mask ───────────────────────────────────────────────
        # mask[v, u] == True  →  pixel lies below (or on) the main diagonal
        #                        → use rendered_np  (upper-right half) 
        # mask[v, u] == False →  pixel lies above the main diagonal
        #                         → use gt_np  (lower-left half)
        ys = np.arange(H, dtype=np.int32).reshape(H, 1)   # (H, 1)
        xs = np.arange(W, dtype=np.int32).reshape(1, W)   # (1, W)
        lower_mask = (ys * W) >= (xs * H)                 # (H, W) bool

        canvas = np.where(lower_mask[:, :, None], rendered_np, gt_np).astype(np.float32)

        # ── Draw a thin white separator along the diagonal ────────────────────
        cv2.line(canvas, (0, 0), (W - 1, H - 1), (1.0, 1.0, 1.0), 2)

        return canvas

