#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
from __future__ import annotations

import sys
from typing import TYPE_CHECKING
import numpy as np
from .general_utils import read_image

if TYPE_CHECKING:  # annotation only; scene.scene imports this module, so import Camera lazily
    from scene.cameras import Camera

WARNED = False

def loadCam(model_params, id, cam_info, resolution_scale, scene_scale, load_image):
    image = cam_info.image
    mask = cam_info.mask
    mask_path = cam_info.mask_path
    if load_image and (image is None):
        image = read_image(cam_info.image_path)
        if mask_path is not None:
            orig_h, orig_w = image.shape[-2:]
            mask = read_image(mask_path, (orig_w, orig_h)).bool()
    if image is not None:
        gt_image = image[:3, ...]
        loaded_mask = None
        if image.shape[0] == 4:
            loaded_mask = image[3:4, ...]
    else:
        gt_image = cam_info.image_path # pass over image path instead
        loaded_mask = None
    if mask_path is not None and mask is None:
        mask = mask_path
    znear = max(scene_scale * 0.0025, 0.01)
    zfar = min(scene_scale * 10.0, 1000.0)
    from scene.cameras import Camera  # deferred: avoids the scene/__init__ import cycle
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  Fx=cam_info.Fx, Fy=cam_info.Fy, Cx=cam_info.Cx, Cy=cam_info.Cy,
                  image=gt_image, gt_alpha_mask=loaded_mask, mask = mask, 
                  image_name=cam_info.image_name, uid=id,
                  image_height=cam_info.height, image_width=cam_info.width,
                  data_device=model_params.data_device, znear=znear, zfar=zfar)


def cameraList_from_camInfos(cam_infos : list, resolution_scale, model_params, 
                            scene_scale : float = 10.0, load_image=True):
    camera_list = []
    id = 0
    N_cams=len(cam_infos)
    for cam_info in cam_infos:
        sys.stdout.write('\r')
        sys.stdout.write("Converting CameraInfo -> Camera {} / {}".format(id, N_cams))
        sys.stdout.flush()
        camera_list.append(loadCam(model_params, id, cam_info, resolution_scale, scene_scale, load_image))
        id += 1
    sys.stdout.write('\n')

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : camera.Fy,
        'fx' : camera.Fx,
        'cx' : camera.Cx,
        'cy' : camera.Cy
    }
    return camera_entry
