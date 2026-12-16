import torch
import torch.nn.functional as F
from kornia.feature import DeDoDe, LightGlue
from typing import Optional

from fgs_loc_utils.geometry_utils import unnormalize_keypoints

def load_extractor(device : torch.device):
    extractor = DeDoDe.from_pretrained(
        detector_weights="L-C4-v2",
        descriptor_weights="B-upright"
    ).to(device).eval()
    return extractor

def load_matcher(device : torch.device):
    matcher = LightGlue(features='dedodeb').to(device).eval()
    return matcher

@torch.inference_mode()
def detect(extractor: DeDoDe, images: torch.Tensor, device,
        num_keypoints: int = 1000, resolution: Optional[tuple] = None):
    """Detect keypoints for a batch of images : Used for caching

    Args:
        images: (B, 3, H, W) or (3, H, W) — auto-unsqueezed to (1, 3, H, W) if 3-D.
        resolution: optional (H, W) to resize all images to before detection.

    Returns:
        kps:   (B, N, 2)  normalized [-1, 1] keypoint coordinates
        conf:  (B, N)     detection confidence scores
        descs: (B, N, D)  descriptors
    """
    images_res = images
    if images.dim() == 3:
        images_res = images.unsqueeze(0)                    # (1, 3, H, W)
    if resolution is not None:
        H, W = resolution
        if images_res.shape[-2] != H or images_res.shape[-1] != W:
            images_res = F.interpolate(images_res, size=(H, W), mode='bilinear', align_corners=False)
    images_res = images_res.to(device)
    kps, conf = extractor.detect(images_res, n=num_keypoints, apply_imagenet_normalization=True)
    return kps, conf, images_res # (B, N, 2), (B, N), (B, N, D)

@torch.inference_mode()
def describe(extractor: DeDoDe, images: torch.Tensor, kps : torch.Tensor):
    """
    Note : This method doesn't perform image resizing to match the input size to the "detect" function, and assume image resizing is applied already.
    """
    descs = extractor.describe(images, kps, apply_imagenet_normalization=True)
    return descs  # (B, N, 2), (B, N), (B, N, D)

@torch.inference_mode()
def detect_and_describe(extractor: DeDoDe, images: torch.Tensor, device,
                        num_keypoints: int = 1000, resolution: Optional[tuple] = None):
    """Detect and describe keypoints for a batch of images.

    Args:
        images: (B, 3, H, W) or (3, H, W) — auto-unsqueezed to (1, 3, H, W) if 3-D.
        resolution: optional (H, W) to resize all images to before detection.

    Returns:
        kps:   (B, N, 2)  normalized [-1, 1] keypoint coordinates
        conf:  (B, N)     detection confidence scores
        descs: (B, N, D)  descriptors
    """
    kps, conf, images_res = detect(extractor, images, device, num_keypoints, resolution)
    descs = describe(extractor, images_res, kps)
    return kps, conf, descs # (B, N, 2), (B, N), (B, N, D)

@torch.inference_mode()
def match_keypoints(matcher, kps1 : torch.Tensor, kps2 : torch.Tensor, desc1 : torch.Tensor, desc2 : torch.Tensor,
          img_size1 : torch.Tensor, img_size2 : torch.Tensor):
    W, H = img_size1[-2], img_size1[-1]
    if len(img_size1.shape) < 2: img_size1 = img_size1.unsqueeze(0)
    kps1_scale = unnormalize_keypoints(kps1, int(W), int(H))

    W, H = img_size2[-2], img_size2[-1]
    if len(img_size2.shape) < 2: img_size2 = img_size2.unsqueeze(0)
    kps2_scale = unnormalize_keypoints(kps2, int(W), int(H))

    img0_dict = {"keypoints": kps1_scale.unsqueeze(0), "descriptors": desc1.unsqueeze(0), "image_size": img_size1}
    img1_dict = {"keypoints": kps2_scale.unsqueeze(0), "descriptors": desc2.unsqueeze(0), "image_size": img_size2}
    matching_result = matcher({"image0" : img0_dict, "image1" : img1_dict})
    return matching_result
