
import cv2
import numpy as np

import os

from PIL import Image as PILImage
from scene.colmap_loader import Camera as ColmapCamera
from scene.colmap_loader import BaseImage

def resize_image(image : PILImage, cam : ColmapCamera):
    orig_width, orig_height = image.size
    new_width = cam.width
    new_height = cam.height
    resized_image = image.resize((new_width, new_height), PILImage.LANCZOS)
    return resized_image

def cam_params_from_colmap_camera(colmap_cam : ColmapCamera):
    if colmap_cam.model in ["SIMPLE_PINHOLE", "SIMPLE_RADIAL"]:
        Fx = Fy = colmap_cam.params[0]
        Cx = colmap_cam.params[1]
        Cy = colmap_cam.params[2]
        dist_coeffs = colmap_cam.params[3:]
    else:
        Fx = colmap_cam.params[0]
        Fy = colmap_cam.params[1]
        Cx = colmap_cam.params[2]
        Cy = colmap_cam.params[3]
        dist_coeffs = colmap_cam.params[4:]
    dist_coeffs_full = np.zeros(4)
    dist_coeffs_full[:len(dist_coeffs)] = dist_coeffs
    K = np.array([[Fx, 0.0, Cx],
                  [0.0, Fy, Cy],
                  [0.0, 0.0, 1.0]])
    return K, dist_coeffs_full


def hist_equalize(image : np.ndarray, hist_equalizer):
    r, g, b = cv2.split(image)
    clahe_b = hist_equalizer.apply(b)
    clahe_g = hist_equalizer.apply(g)
    clahe_r = hist_equalizer.apply(r)

    # merge
    clahe_image_rgb = cv2.merge((clahe_r, clahe_g, clahe_b))
    return clahe_image_rgb

def undistort(distorted_image : np.ndarray, camera_matrix : np.ndarray, distortion_coeffs):
    # read
    if distorted_image is None:
        raise ValueError("distorted_image is None")
    # undistort
    undistorted_image = cv2.undistort(distorted_image, camera_matrix, distortion_coeffs)
    dummy_mask = np.ones(distorted_image.shape[:2], dtype=np.uint8)*255
    undistort_mask = cv2.undistort(dummy_mask, camera_matrix, distortion_coeffs)
    return undistorted_image, undistort_mask

def preprocess_image(colmap_cam : ColmapCamera, colmap_image : BaseImage, scene_dir : str, hist_equalizer : cv2.CLAHE):
    # read image
    image_path = os.path.join(scene_dir, colmap_image.name)
    image_pil = PILImage.open(image_path).convert("RGB")
    # resize
    image_pil = resize_image(image_pil, colmap_cam)
    # to numpy
    image_np = np.array(image_pil)
    # get camera params
    K, dist_coeffs = cam_params_from_colmap_camera(colmap_cam)
    # undistort
    undistorted_image, undistort_mask = undistort(image_np, K, dist_coeffs)
    # hist equalize
    undistorted_image = hist_equalize(undistorted_image, hist_equalizer)
    return undistorted_image, undistort_mask