import torch
from typing import Optional

from fgs_loc_utils.geometry_utils import get_Tcw
from scene import GaussianModel
from scene.cameras import Camera
import torch.nn.functional as F

determine_visibility_using_influence = False

def project_points(X_w: torch.Tensor, cam: Camera):
    """
    Project arbitrary 3D world-space points to 2D image coordinates.

    Args:
        X_w : (M, 3) 3D points in world coordinates
        cam : Camera with intrinsics and extrinsics

    Returns:
        uvs : (M, 2) projected pixel coordinates
        zs  : (M,) depth along the optical axis
    """
    device = X_w.device
    Tcw = get_Tcw(cam).to(device)
    X_c = (Tcw[:3, :3] @ X_w.T).T + Tcw[:3, 3].unsqueeze(0)
    zs = X_c[:, 2]
    K = cam.K.to(device)
    uvw = K @ X_c.T
    w = uvw[2, :]
    w_safe = torch.where(w.abs() < 1e-8, torch.ones_like(w) * 1e-8, w)
    uvs = uvw[:2, :].T / w_safe.unsqueeze(1)
    return uvs, zs

def project_gaussians(gaussians : GaussianModel, cam : Camera, gs_mask : Optional[torch.Tensor] = None):
    """
    Project 3D gaussians to 2D image coordinates.
    
    Args:
        gaussians: GaussianModel containing 3D gaussians
        cam: Camera with intrinsics and extrinsics
        gs_mask: Boolean mask of shape (N,) indicating which gaussians to project
    
    Returns:
        uvs: 2D projected pixel coordinates, shape (M, 2) where M = gs_mask.sum()
        zs: Distance to image plane (depth), shape (M,)
    """
    device = gaussians.device
    Tcw = get_Tcw(cam).to(device)
    
    # Get world coordinates of masked gaussians
    X_w = gaussians.get_xyz[gs_mask] if gs_mask is not None else gaussians.get_xyz  # (M, 3) where M = gs_mask.sum()
    
    # Transform to camera coordinates: X_c = R @ X_w + t
    # Using Tcw[:3, :3] as rotation and Tcw[:3, 3] as translation
    X_c = (Tcw[:3, :3] @ X_w.T).T + Tcw[:3, 3].unsqueeze(0)  # (M, 3)
    
    # Extract depths (z coordinates)
    zs = X_c[:, 2]  # (M,)
    
    # Project to 2D using camera intrinsics: [u, v, w]^T = K @ [X, Y, Z]^T
    K = cam.K.to(device)
    X_c_T = X_c.T  # (3, M)
    uvw = K @ X_c_T  # (3, M)
    
    # Normalize by depth to get pixel coordinates: u = u'/w, v = v'/w
    # Avoid division by zero for points behind camera
    w = uvw[2, :]  # (M,)
    w_safe = torch.where(w.abs() < 1e-8, torch.ones_like(w) * 1e-8, w)
    uvs = uvw[:2, :].T / w_safe.unsqueeze(1)  # (M, 2)
    
    return uvs, zs

def evaluate_depth_error(depth_map: torch.Tensor, zs : torch.Tensor, med_depth : float,
                                uv_grid : torch.Tensor, use_inv_depth : bool = False):
    sampled_depth = F.grid_sample(depth_map.unsqueeze(0).unsqueeze(0), uv_grid, mode = 'nearest', align_corners=True).view(-1)
    if use_inv_depth:
        depth_error = torch.abs(sampled_depth - zs) / sampled_depth
    else:
        depth_error = torch.abs(sampled_depth - zs) / med_depth
    return depth_error


