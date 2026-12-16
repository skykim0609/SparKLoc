from typing import NamedTuple, Optional
import numpy as np
from gs_utils.graphics_utils import BasicPointCloud
import torch

class CameraInfo(NamedTuple):
    uid: int
    R: np.ndarray
    T: np.ndarray
    Fx: float
    Fy: float
    Cx : float
    Cy : float
    image: torch.Tensor # just directly map to pil image
    image_path: str
    image_name: str
    width: int
    height: int
    # mask
    mask_path : str
    mask : Optional[torch.Tensor] = None
    # depth
    depth: Optional[np.ndarray] = None
    depth_path: Optional[str] = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str