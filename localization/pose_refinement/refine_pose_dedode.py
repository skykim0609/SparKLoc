import numpy as np
import torch
import torch.nn.functional as F
import poselib

from kornia.feature import DeDoDe, LightGlue

from fgs_loc_utils.geometry_utils import quat_to_rotmat, DepthUnprojector, unnormalize_keypoints
from localization.pose_refinement.dedode_utils import detect_and_describe, match_keypoints

from gaussian_renderer import render_gaussians

from arguments import LocalizationParams
from scene.cameras import Camera
from copy import copy

from localization.evaluation.timing_utils import Profiler, NULL_PROFILER

# DeDoDe detection resolution (square, divisible by 14 for the DINOv2 backbone) and
# the number of keypoints detected per image. Normalized [-1, 1] keypoints are
# resolution-independent, so matches are recovered directly in the original resolution.
DEDODE_RESOLUTION = (784, 784)
DEDODE_NUM_KEYPOINTS = 2000

def compute_resolution(H_org, W_org, divisor = 14, max_size = 1024):
    if H_org >= W_org and H_org > max_size:
        H = max_size
        W = W_org / (H_org / max_size)
    elif H_org < W_org and W_org > max_size:
        W = max_size
        H = H_org / (W_org / max_size)
    else:
        H, W = H_org, W_org
    H_out = int((H // divisor) * divisor)
    W_out = int((W // divisor) * divisor)
    return H_out, W_out


@torch.no_grad()
def refine_pose(extractor: DeDoDe, matcher: LightGlue, cam: Camera, render_args: list,
                Tcw_init: torch.Tensor, gaussians, unprojector: DepthUnprojector,
                loc_params: LocalizationParams, profiler: Profiler = NULL_PROFILER):
    """
    Computes the relative transform between the reference image (rendered at the initial
    pose) and the query camera (cam) using DeDoDe keypoint detection/description,
    LightGlue matching, and PnP pose estimation.

    Args:
        extractor: Loaded DeDoDe detector+descriptor model.
        matcher: Loaded LightGlue matcher (features='dedodeb').
        cam: Camera object containing intrinsics and the query image.
        render_args: Render arguments passed to render_gaussians.
        Tcw_init: Initial camera pose (4, 4) torch.Tensor.
        gaussians: Gaussian model to render the reference view from.
        unprojector: DepthUnprojector instance.
        loc_params: Localization parameters (thresholds).
        profiler: Optional profiler for timing.

    Returns:
        success: bool, whether pose estimation succeeded.
        Tcw_refined: (4, 4) torch.Tensor, refined camera pose (world -> query camera).
                     Returns the initial pose if estimation fails.
        inliers: PnP inlier mask (empty list on failure).
    """
    device = unprojector.device
    K = cam.K.to(device)
    img_q = cam.original_image.to(device)  # (3, H, W) in [0, 1]

    cam_r = copy(cam)
    R_cw_est_T = Tcw_init[:3, :3].T.cpu().numpy()
    t_cw_est = Tcw_init[:3, 3].cpu().numpy()
    cam_r.modify_transforms(R_cw_est_T, t_cw_est)

    # GPU section: render at the initial pose, unproject depth, detect/describe
    # keypoints with DeDoDe, and match them with LightGlue.
    with profiler.gpu('t2'):
        render_pkg = render_gaussians(cam_r, gaussians, *render_args)
        img_r = render_pkg['render'].to(device)  # (3, H, W) in [0, 1]
        depth_r = render_pkg['depth']
        alpha_r = render_pkg['alpha'].clamp_min(0.001)
        depth_r = (depth_r / F.softplus(alpha_r, beta=20.0)).squeeze()

        # Unproject depth to 3D pointcloud in the reference camera's coordinate frame.
        # depth_valid_mask already encodes the coarse_depth_thr via min_depth.
        depth_pcd, depth_valid_mask = unprojector.depth_to_pointcloud(
            depth_r.squeeze(), K, torch.eye(4).to(device), pixel_align=True, min_depth=loc_params.coarse_depth_thr
        )  # depth_pcd: (H, W, 3), depth_valid_mask: (H, W)

        # Alpha mask: reject pixels where Gaussian coverage is below coarse_alpha_thr.
        alpha_mask = (alpha_r.squeeze() >= loc_params.coarse_alpha_thr)  # (H, W)
        valid_mask = depth_valid_mask & alpha_mask  # (H, W)

        H, W = img_q.shape[1], img_q.shape[2]
        H_in, W_in = compute_resolution(H, W, divisor = 14)

        # --- 1. Detect + describe keypoints on both images (DeDoDe) ---
        # Inputs are [0, 1] RGB; DeDoDe applies ImageNet normalization internally.
        kps_q, _conf_q, desc_q = detect_and_describe(extractor, img_q, device, num_keypoints=DEDODE_NUM_KEYPOINTS, resolution=(H_in, W_in))  # (1, N, 2) normalized [-1, 1], (1, N), (1, N, D)
        kps_r, _conf_r, desc_r = detect_and_describe(extractor, img_r, device, num_keypoints=DEDODE_NUM_KEYPOINTS, resolution=(H_in, W_in) )

        # --- 2. Match keypoints (LightGlue) ---
        # img_size is laid out so that img_size[-2] == W and img_size[-1] == H
        # (the convention expected by match_keypoints / dedode_utils).
        img_size = torch.tensor([W, H], device=device)
        matching_result = match_keypoints(
            matcher, kps_q[0], kps_r[0], desc_q[0], desc_r[0], img_size, img_size
        )
        matches = matching_result['matches'][0]  # (M, 2): [query_idx, reference_idx]

    success = False
    Tcw_refined = Tcw_init.clone()
    inliers = []

    if matches.shape[0] == 0:
        return success, Tcw_refined, inliers

    # CPU section: recover matched pixel coordinates, retrieve 3D points, and run RANSAC PnP.
    with profiler.cpu('t2'):
        # --- 3. Recover matched keypoints in original image pixel coordinates ---
        idx_q = matches[:, 0]
        idx_r = matches[:, 1]
        mk_q = kps_q[0][idx_q]  # (M, 2) normalized [-1, 1]
        mk_r = kps_r[0][idx_r]

        matches_q = unnormalize_keypoints(mk_q, W, H).cpu().numpy().astype(np.float64)  # (M, 2) pixel (x, y)
        matches_r = unnormalize_keypoints(mk_r, W, H).cpu().numpy().astype(np.float64)

        # --- 4. Retrieve 3D points from depth pointcloud at reference match locations ---
        x_r = np.clip(np.round(matches_r[:, 0]).astype(int), 0, W - 1)
        y_r = np.clip(np.round(matches_r[:, 1]).astype(int), 0, H - 1)

        pts3d = depth_pcd[y_r, x_r].cpu().numpy()   # (M, 3)
        valid = valid_mask[y_r, x_r].cpu().numpy()  # (M,) bool

        # Filter by valid depth
        pts2d_valid = matches_q[valid].astype(np.float64)
        pts3d_valid = pts3d[valid].astype(np.float64)

        if len(pts2d_valid) < 6:
            return success, Tcw_refined, inliers

        # --- 5. PnP RANSAC to estimate relative pose (using poselib) ---
        poselib_cam = {
            'model': 'PINHOLE',
            'width': cam.image_width,
            'height': cam.image_height,
            'params': [cam.Fx, cam.Fy, cam.Cx, cam.Cy],
        }
        ransac_options = {
            'max_iterations': 10000,
            'min_iterations': 500,
            'max_reproj_error': 3.0,
            'success_prob': 0.9999,
        }
        pose, info = poselib.estimate_absolute_pose(
            pts2d_valid, pts3d_valid, poselib_cam, ransac_options
        )

    if np.isnan(pose.q).any() or np.isnan(pose.t).any():
        return success, Tcw_refined, inliers

    # Build 4x4 transform matrix: T_q_ref (reference frame -> query camera frame)
    R_mat = quat_to_rotmat(pose.q)  # (3, 3)
    T_q_ref = np.eye(4, dtype=np.float64)
    T_q_ref[:3, :3] = R_mat
    T_q_ref[:3, 3] = pose.t
    T_q_ref = torch.from_numpy(T_q_ref).float().to(Tcw_init.device)

    Tcw_refined = T_q_ref @ Tcw_init
    return True, Tcw_refined, info['inliers']
