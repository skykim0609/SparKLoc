import numpy as np
import torch.nn.functional as F
import poselib
import torch

from localization.pose_refinement.mast3r_utils import get_resize_function
from fgs_loc_utils.geometry_utils import quat_to_rotmat, DepthUnprojector
from dust3r.inference import inference
from dust3r.utils.geometry import geotrf
from mast3r.fast_nn import fast_reciprocal_NNs
from mast3r.model import AsymmetricMASt3R

from gaussian_renderer import render_gaussians

from arguments import LocalizationParams
from scene.cameras import Camera
from copy import copy

from localization.evaluation.timing_utils import Profiler, NULL_PROFILER

@torch.no_grad()
def refine_pose(mast3r_model : AsymmetricMASt3R, cam : Camera, render_args : list, Tcw_init : torch.Tensor,
                gaussians, unprojector : DepthUnprojector, loc_params : LocalizationParams,
                profiler : Profiler = NULL_PROFILER):
    """
    Computes the relative transform between the reference image (img_r) and the query camera (cam)
    using MASt3R descriptor matching and PnP pose estimation.

    Args:
        mast3r_model: Loaded MASt3R model
        cam: Camera object containing intrinsics and the query image
        render_args: Render arguments passed to render_gaussians
        Tcw_init: Initial camera pose (4, 4) torch.Tensor
        unprojector: DepthUnprojector instance

    Returns:
        success: bool, whether pose estimation succeeded
        T_q_ref: (4, 4) torch.Tensor, relative transform (reference camera frame -> query camera frame)
                 Returns None if estimation fails.
        n_inliers: int, number of PnP inliers
    """
    device = unprojector.device
    K = cam.K.to(device)
    img_q = cam.original_image.to(device)  # (3, H, W) in [0, 1]

    cam_r = copy(cam)
    R_cw_est_T = Tcw_init[:3, :3].T.cpu().numpy()
    t_cw_est = Tcw_init[:3, 3].cpu().numpy()
    cam_r.modify_transforms(R_cw_est_T, t_cw_est)

    # GPU section: render at the initial pose, unproject depth, prepare images,
    # run MASt3R inference, and find reciprocal nearest-neighbor matches.
    with profiler.gpu('t2'):
        render_pkg = render_gaussians(cam_r, gaussians, *render_args)
        img_r = render_pkg['render']
        depth_r = render_pkg['depth']
        alpha_r = render_pkg['alpha']
        depth_r = (depth_r / F.softplus(alpha_r, beta = 20.0)).squeeze()

        # Unproject depth to 3D pointcloud in the reference camera's coordinate frame.
        # depth_valid_mask already encodes the coarse_depth_thr via min_depth.
        depth_pcd, depth_valid_mask = unprojector.depth_to_pointcloud(
            depth_r.squeeze(), K, torch.eye(4).to(device), pixel_align=True, min_depth=loc_params.coarse_depth_thr
        )  # depth_pcd: (H, W, 3), depth_valid_mask: (H, W)

        # Alpha mask: reject pixels where Gaussian coverage is below coarse_alpha_thr.
        alpha_mask = (F.softplus(alpha_r, beta=20.0).squeeze() >= loc_params.coarse_alpha_thr)  # (H, W)
        valid_mask = depth_valid_mask & alpha_mask  # (H, W)

        H, W = img_q.shape[1], img_q.shape[2]

        # --- 1. Prepare images for MASt3R ---
        maxdim = max(mast3r_model.patch_embed.img_size)
        patch_size = mast3r_model.patch_embed.patch_size
        resize_func, to_rescaled, to_orig = get_resize_function(maxdim, patch_size, H, W)

        # Normalize from [0, 1] to [-1, 1] (MASt3R expected range) and resize
        img_q_norm = img_q * 2.0 - 1.0  # (3, H, W)
        img_r_norm = img_r.to(device) * 2.0 - 1.0  # (3, H, W)

        img_q_resized = resize_func(img_q_norm)  # (3, H', W')
        img_r_resized = resize_func(img_r_norm)  # (3, H', W')

        # --- 2. Run MASt3R inference ---
        imgs = []
        for idx, img in enumerate([img_q_resized, img_r_resized]):
            imgs.append(dict(
                img=img.unsqueeze(0),
                true_shape=np.int32([img.shape[1:]]),
                idx=idx,
                instance=str(idx)
            ))

        with torch.no_grad():
            output = inference([tuple(imgs)], mast3r_model, device, batch_size=1, verbose=False)
        pred1, pred2 = output['pred1'], output['pred2']

        # --- 3. Extract descriptors and find reciprocal nearest-neighbor matches ---
        desc_q = pred1['desc'].squeeze(0).detach()  # (H', W', D)
        desc_r = pred2['desc'].squeeze(0).detach()  # (H', W', D)

        fast_nn_params = dict(device=device, dist='dot', block_size=2**13)
        matches_im_r, matches_im_q = fast_reciprocal_NNs(
            desc_r, desc_q, subsample_or_initxy1=8, **fast_nn_params
        )  # (N, 2) each, in (x, y) format in rescaled image coordinates
    success = False
    T_q_ref = torch.eye(4).to(Tcw_init.device)
    inliers = []

    if len(matches_im_q) == 0:
        return success, T_q_ref, inliers

    # CPU section: rescale matches, retrieve 3D points, and run RANSAC PnP.
    with profiler.cpu('t2'):
        # --- 4. Rescale matches back to original image coordinates ---
        matches_q = matches_im_q.astype(np.float64)
        matches_r = matches_im_r.astype(np.float64)

        # cv2 -> colmap convention (+0.5 offset)
        matches_q[:, 0] += 0.5
        matches_q[:, 1] += 0.5
        matches_r[:, 0] += 0.5
        matches_r[:, 1] += 0.5

        # Transform from rescaled coordinates to original resolution
        matches_q = geotrf(to_orig, matches_q, norm=True)
        matches_r = geotrf(to_orig, matches_r, norm=True)

        # colmap -> cv2 convention (-0.5 offset)
        matches_q[:, 0] -= 0.5
        matches_q[:, 1] -= 0.5
        matches_r[:, 0] -= 0.5
        matches_r[:, 1] -= 0.5

        # --- 5. Retrieve 3D points from depth pointcloud at reference match locations ---
        x_r = np.clip(np.round(matches_r[:, 0]).astype(int), 0, W - 1)
        y_r = np.clip(np.round(matches_r[:, 1]).astype(int), 0, H - 1)

        pts3d = depth_pcd[y_r, x_r].cpu().numpy()   # (N, 3)
        valid = valid_mask[y_r, x_r].cpu().numpy()   # (N,) bool

        # Filter by valid depth
        pts2d_valid = matches_q[valid].astype(np.float64)
        pts3d_valid = pts3d[valid].astype(np.float64)

        if len(pts2d_valid) < 6:
            return success, T_q_ref, inliers

        # --- 6. PnP RANSAC to estimate relative pose (using poselib) ---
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
        return success, T_q_ref, inliers

    # Build 4x4 transform matrix: T_q_ref (reference frame -> query camera frame)
    R_mat = quat_to_rotmat(pose.q)  # (3, 3)
    T_q_ref = np.eye(4, dtype=np.float64)
    T_q_ref[:3, :3] = R_mat
    T_q_ref[:3, 3] = pose.t
    T_q_ref = torch.from_numpy(T_q_ref).float().to(Tcw_init.device)
    Tcw_refined = T_q_ref @ Tcw_init
    return True, Tcw_refined, info['inliers']






