import torch
from torch import nn
import numpy as np
import os
from gs_utils.graphics_utils import getWorld2View2, getProjectionMatrix2
from typing import Union, Optional, Iterable, Tuple
from gs_utils.general_utils import read_image, resize_image_tensor, determine_image_params
import logging

logger = logging.getLogger(__name__)

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, Fx, Fy, Cx, Cy, image : Union[torch.Tensor, str], gt_alpha_mask : Optional[torch.Tensor],
                 mask : Union[torch.Tensor, str, None], image_name, uid, image_height, image_width, 
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cpu", 
                 cuda_device = torch.device('cuda'), znear=0.01, zfar = 100.0):
        super(Camera, self).__init__()
        self.uid = uid
        self.colmap_id = colmap_id
        self.image_width, self.image_height, self.Fx, self.Fy, self.Cx, self.Cy = determine_image_params(image_width, image_height, Fx, Fy, Cx, Cy)
        self.d_theta = torch.nn.Parameter(torch.zeros((1, 3), requires_grad = True, device = cuda_device))
        self.d_rho = torch.nn.Parameter(torch.zeros((1, 3), requires_grad = True, device = cuda_device))
        self.image_name = image_name
        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            logger.warning(f"Custom device {data_device} failed ({e}), fallback to default cuda device")
            self.data_device = torch.device("cuda")
        self._original_image : Union[torch.Tensor, str] = image
        if isinstance(image, torch.Tensor):
            self._original_image = self._original_image.clamp(0.0, 1.0).to(self.data_device)
        else:
            assert os.path.exists(self._original_image), f"Path to {self._original_image} does not exist"
        self._mask : Union[torch.Tensor, str, None] = mask
        if isinstance(mask, torch.Tensor):
            self._mask = self._mask.to(self.data_device)
        else:
            if mask is not None: assert os.path.exists(mask) and f"Path to {mask} does not exist"
        if gt_alpha_mask is not None and isinstance(self._original_image, torch.Tensor):
            self._original_image *= gt_alpha_mask.to(self.data_device)
        self.zfar = zfar
        self.znear = znear

        self.trans = trans
        self.scale = scale

        # transform matrix : save at cuda.
        self.projection_matrix = getProjectionMatrix2(self.Fx, self.Fy, self.Cx, self.Cy, self.image_width, self.image_height, self.znear,
                                                      self.zfar).transpose(0, 1).cuda()
        self.R = None
        self.T = None
        self.world_view_transform = None
        self.full_proj_transform = None
        self.camera_center = None
        self.modify_transforms(R, T)

    @property
    def K(self):
        return torch.tensor([[self.Fx, 0.0, self.Cx],[0.0, self.Fy, self.Cy],[0.0, 0.0, 1.0]], dtype=torch.float32)

    @property
    def original_image(self):
        if isinstance(self._original_image, torch.Tensor):
            img = self._original_image
            if img.shape[2] != self.image_width or img.shape[1] != self.image_height:
                img = resize_image_tensor(img, self.image_width, self.image_height)
        else:
            img = read_image(self._original_image, (self.image_width, self.image_height)).to(self.data_device)
        return img.clamp(0.0, 1.0)
    
    def has_mask(self):
        return self._mask is not None

    @property
    def mask(self):
        # Return mask of (H, W) if available
        if self._mask is None:
            mask = torch.ones((self.image_height, self.image_width), dtype=bool).to(self.data_device)
        elif isinstance(self._mask, torch.Tensor):
            mask = self._mask.to(self.data_device)
            if mask.shape[2] != self.image_width or mask.shape[1] != self.image_height:
                mask = resize_image_tensor(mask, self.image_width, self.image_height)
        elif isinstance(self._mask, str):
            mask = read_image(self._mask, (self.image_width, self.image_height)).bool().to(self.data_device)
        return mask

    def modify_transforms(self, Rnew, Tnew):
        """
        Modifies transform of the camera extrinsic to a new one
        :param Rnew: Rcw.T
        :param Tnew: tcw
        """
        self.R = Rnew
        self.T = Tnew
        self.world_view_transform = torch.tensor(getWorld2View2(Rnew, Tnew, self.trans, self.scale)).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    def modify_intrinsics(self, Fx, Fy, Cx, Cy, width, height, znear = 0.01, zfar = 100.0):
        self.Fx = Fx
        self.Fy = Fy
        self.Cx = Cx
        self.Cy = Cy
        self.image_width = width
        self.image_height = height
        self.znear = znear
        self.zfar = zfar
        self.projection_matrix = getProjectionMatrix2(Fx, Fy, Cx, Cy, self.image_width, self.image_height, self.znear,
                                                      self.zfar).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0)).squeeze(0)
        if isinstance(self._original_image, torch.Tensor):
            if self._original_image.shape[2] != width or self._original_image.shape[1] != height:
                self._original_image = resize_image_tensor(self._original_image, width, height)

    def modify_resolution(self, ratio : Union[Tuple[float, float], float]):
        if isinstance(ratio, Iterable):
            w_factor, h_factor = ratio
        else:
            w_factor = h_factor = ratio
        Fx = self.Fx * w_factor
        Fy = self.Fy * h_factor
        Cx = self.Cx * w_factor
        Cy = self.Cy * h_factor
        width = int(round(self.image_width * w_factor))
        height = int(round(self.image_height * h_factor))
        self.modify_intrinsics(Fx, Fy, Cx, Cy, width, height)

    def __repr__(self):
        string = f"Camera {self.uid}({self.image_name}) with Tcw :\n {self.world_view_transform.cpu().transpose(0,1).numpy()}"
        return string

