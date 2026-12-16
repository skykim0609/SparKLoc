import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import cv2
import numpy as np
from typing import Optional

def apply_clahe(img : torch.Tensor, clahe : cv2.CLAHE)->torch.Tensor:
    def _hist_equalize(image : np.ndarray):
        r, g, b = cv2.split(image)
        clahe_b = clahe.apply(b)
        clahe_g = clahe.apply(g)
        clahe_r = clahe.apply(r)

        # merge
        clahe_image_rgb = cv2.merge((clahe_r, clahe_g, clahe_b))
        return clahe_image_rgb
    img_ = (img.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    img_ = _hist_equalize(img_)
    img_ = torch.from_numpy(img_).permute(2, 0, 1).to(img.device).float() / 255.0
    return img_


def dilated_gradient_map(
    img : torch.Tensor,
    dilation : int,
    gaussian_kernel_size : int = 5,
    gaussian_sigma : float = 3.0,
    clahe : Optional[cv2.CLAHE] = None
)->torch.Tensor:
    """
    Detect salient points in an image using gradient-based method.
    
    Args:
        img: Input image tensor of shape (C, H, W)
        dilation: Kernel size for dilation (max pooling)
        gaussian_kernel_size: Size of Gaussian kernel for blurring
        
    Returns:
        Dilated gradient intensity map of shape (H, W)
    """
    # Step 1: Apply Gaussian blur
    # F.gaussian_blur expects (N, C, H, W) or (C, H, W), so we can use it directly
    img_ = img.clone()
    if clahe is not None:
        img_ = apply_clahe(img_, clahe)
    if gaussian_sigma > 0:
        img_blurred = TF.gaussian_blur(img_.unsqueeze(0), kernel_size=gaussian_kernel_size, sigma=gaussian_sigma).squeeze(0)
    else:
        img_blurred = img_
    
    # Step 2: Apply Sobel filter to get gradients
    # Create Sobel kernels
    sobel_x = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    
    sobel_y = torch.tensor([[-1, -2, -1],
                            [0, 0, 0],
                            [1, 2, 1]], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    
    # Convert to grayscale if multi-channel
    if img_blurred.shape[0] == 1:
        gray = img_blurred[0]
    elif img_blurred.shape[0] == 3:
        # Use standard RGB to grayscale conversion weights
        gray = 0.299 * img_blurred[0] + 0.587 * img_blurred[1] + 0.114 * img_blurred[2]
    else:
        # For other channel counts, take mean across channels
        gray = img_blurred.mean(dim=0)
    
    # Add batch and channel dimensions for convolution: (1, 1, H, W)
    gray = gray.unsqueeze(0).unsqueeze(0)
    
    # Apply Sobel filters
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    
    # Compute gradient magnitude (norm)
    gradient_intensity = torch.sqrt(grad_x ** 2 + grad_y ** 2)
    
    # Remove batch and channel dimensions: (H, W)
    gradient_intensity = gradient_intensity.squeeze()
    
    # Step 3: Dilate using max_pool2d
    # Add batch and channel dimensions for max_pool2d: (1, 1, H, W)
    gradient_intensity = gradient_intensity.unsqueeze(0).unsqueeze(0)
    
    # Apply max pooling with kernel_size=dilation and stride=1, padding to maintain size
    if dilation > 0:
        padding = dilation // 2
        dilated_gradient = F.max_pool2d(
            gradient_intensity,
            kernel_size=dilation,
            stride=1,
            padding=padding
        )
    else:
        dilated_gradient = gradient_intensity
    # Remove batch and channel dimensions: (H, W)
    dilated_gradient = dilated_gradient.squeeze(0).squeeze(0)
    return dilated_gradient