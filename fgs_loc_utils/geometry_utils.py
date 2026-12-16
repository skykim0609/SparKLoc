from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Union

import torch
import numpy as np
import torch.nn.functional as F

if TYPE_CHECKING:  # annotation only; a runtime import would cycle through scene/__init__
    from scene.cameras import Camera

def get_Twc(cam : Camera):
    T_cw = get_Tcw(cam)
    T_wc = torch.eye(4, dtype = T_cw.dtype)
    T_wc[:3, :3] = T_cw[:3, :3].transpose(0, 1)
    T_wc[:3, 3:4] = -T_wc[:3, :3] @ T_cw[:3, 3:4]
    return T_wc

def get_Tcw(cam : Camera):
    R_cw = cam.R.T
    t_cw = cam.T
    T_cw = torch.eye(4)
    T_cw[:3, :3] = torch.from_numpy(R_cw).cuda()
    T_cw[:3, 3] = torch.from_numpy(t_cw).cuda()
    return T_cw

class DepthUnprojector:
    def __init__(self, device):
        self.device = device
        self.homo_pixel_coords : dict[tuple, torch.Tensor] = {}

    def get_coordinate_grid_flat(self, H, W):
        if (H, W) not in self.homo_pixel_coords:
            uv_grid = torch.stack(
                torch.meshgrid(
                    torch.arange(W, device=self.device, dtype=torch.float32),
                    torch.arange(H, device=self.device, dtype=torch.float32),
                    indexing='xy'
                ),
                dim=-1
            )
            pixel_coords_homo = F.pad(uv_grid, (0, 1), 'constant', 1.0)
            self.homo_pixel_coords[(H, W)] = pixel_coords_homo.view(-1, 3).to(self.device)
        return self.homo_pixel_coords[(H, W)] # (

    def unproject(self, depth: torch.Tensor, K_inv: torch.Tensor, min_depth : float = 0.03) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = depth.shape
        pixel_coords_homo_flat = self.get_coordinate_grid_flat(H, W)

        rays_cam = pixel_coords_homo_flat @ K_inv.T
        points_cam = rays_cam * depth.view(-1, 1)

        valid_mask = depth.view(-1) > min_depth
        return points_cam, valid_mask

    def transform(self, points: torch.Tensor, T_ts: torch.Tensor) -> torch.Tensor:
        """
        transform points in "source(s)" frame to "target(t)" frame using T_ts : Xt = T_ts @ Xs
        """
        points_homo = F.pad(points, (0, 1), 'constant', 1.0)
        points_transformed_homo = points_homo @ T_ts.T
        return points_transformed_homo[:, :3]

    def depth_to_pointcloud(self, depth : torch.Tensor, K_depth : torch.Tensor, T_wd : torch.Tensor, pixel_align = True,
                            min_depth : float = 0.0):
        depth = depth.squeeze(0)
        H, W = depth.shape
        device = self.device
        K_inv = torch.inverse(K_depth).to(device)
        T_wd = T_wd.to(device)

        # Unproject all points and get a mask of the valid ones
        points_cam, valid_mask = self.unproject(depth, K_inv, min_depth)

        # Transform all points to the world frame
        points_w = self.transform(points_cam, T_wd)
        if pixel_align:
            #Create a zero-filled grid of the final shape
            output_grid = torch.zeros(H * W, 3, device=device)
            # Use the mask to place the valid transformed points into the grid
            output_grid[valid_mask] = points_w[valid_mask]
            # Reshape to the original image dimensions
            return output_grid.view(H, W, 3), valid_mask.view(H, W)
        else:
            return points_w, valid_mask # (N, 3), (N,)


def project_points(X_w : torch.Tensor, cam : Camera):
    device = X_w.device
    Tcw = get_Tcw(cam).to(device)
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

def evaluate_in_frustum_points(uvs : torch.Tensor, zs : torch.Tensor, H : int, W : int)->torch.Tensor:
    """
    Returns a boolean mask indicating which points are valid (in-frustum).
    
    Args:
        uvs: (N, 2) tensor with pixel coordinates (u, v) where u is column (x) and v is row (y)
        zs: (N,) tensor with depth values (z coordinates)
        H: Image height
        W: Image width
    
    Returns:
        (N,) boolean mask where True indicates valid points:
        - uvs are within image bounds [0, W) x [0, H)
        - zs are positive (> 0)
    """
    # Check if u (x) coordinates are in [0, W)
    u_valid = (uvs[:, 0] >= 0) & (uvs[:, 0] < W)
    
    # Check if v (y) coordinates are in [0, H)
    v_valid = (uvs[:, 1] >= 0) & (uvs[:, 1] < H)
    
    # Check if depths are positive
    z_valid = zs > 0
    
    # Point is valid if all conditions are met
    in_frustum_mask = u_valid & v_valid & z_valid
    
    return in_frustum_mask

def quat_to_rotmat(q):
    """
    Convert quaternion [w, x, y, z] to 3x3 rotation matrix.
    """
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)  # normalize
    w, x, y, z = q

    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ])
    return R

def unnormalize_keypoints(uvs_n: Union[torch.Tensor, np.ndarray], width: int, height: int) -> Union[torch.Tensor, np.ndarray]:
    """Convert normalized [-1, 1] keypoint coordinates back to pixel coordinates.

    The detection/matching convention maps a pixel (x=col, y=row) in
    [0, W] x [0, H] to [-1, 1] via ``x_n = 2x/W - 1``. This inverts it:
    ``x = (x_n + 1) * W / 2``, ``y = (y_n + 1) * H / 2``.

    Args:
        uvs_n: (N, 2) normalized coordinates in (u=x=col, v=y=row) order, in
            [-1, 1]. Accepts a ``torch.Tensor`` or ``numpy.ndarray``.
        width: Image width W in pixels.
        height: Image height H in pixels.

    Returns:
        (N, 2) pixel coordinates, matching the type/dtype/device of ``uvs_n``.
    """
    if isinstance(uvs_n, np.ndarray):
        scale = np.asarray([width, height], dtype=uvs_n.dtype)
        return (uvs_n + 1.0) * scale / 2.0
    scale = torch.tensor([width, height], dtype=uvs_n.dtype, device=uvs_n.device)
    return (uvs_n + 1.0) * scale / 2.0