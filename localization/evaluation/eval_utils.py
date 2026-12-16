import torch
import numpy as np
from scene.cameras import Camera
from fgs_loc_utils.geometry_utils import get_Tcw
from scipy.spatial.transform import Rotation as R

def pose_diff(T_qw_est : torch.Tensor, cam : Camera)->tuple[torch.Tensor, torch.Tensor]:
    Tcw = get_Tcw(cam).to(T_qw_est.device)
    T_err = Tcw @ T_qw_est.inverse()
    R_err = T_err[:3, :3]
    t_err = T_err[:3, 3]
    return t_err, R_err

def error_norm(t_err : torch.Tensor, R_err : torch.Tensor, deg : bool = True, cm : bool = True)->tuple[float, float]:
    dR = R.from_matrix(R_err.cpu().numpy())
    t_dist = t_err.norm().item()
    R_dist = float(np.linalg.norm(dR.as_rotvec()))
    if deg:
        R_dist = R_dist * 180.0 / np.pi
    if cm:
        t_dist = t_dist * 100.0
    return t_dist, R_dist

def pose_error(T_qw_est : torch.Tensor, cam : Camera, deg : bool = True, cm : bool = True)->tuple[float, float]:
    return error_norm(*pose_diff(T_qw_est, cam), deg, cm)