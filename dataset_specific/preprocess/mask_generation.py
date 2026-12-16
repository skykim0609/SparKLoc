"""Dynamic-object and sky masks from Mask2Former panoptic segmentation (preprocessing only).

Mask2Former is not a dependency of the main environment: detectron2 does not build against
PyTorch >= 2.0. Install detectron2 and clone https://github.com/facebookresearch/Mask2Former in a
separate environment, download the COCO panoptic Swin-L checkpoint ``model_final_f07440.pkl``, and
pass the checkout via ``mask2former_root`` (or the environment variable ``MASK2FORMER_ROOT``).
detectron2 / mask2former are imported only when a masker is built, so importing this module is free.
"""

import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch

CONFIG_REL_PATH = "configs/coco/panoptic-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_100ep.yaml"
WEIGHTS_FILE = "model_final_f07440.pkl"
COCO_SKY_CATEGORY_ID = 119


class stuff_masker(torch.nn.Module):
    """Panoptic Mask2Former returning a non-dynamic ("stuff") mask and a non-sky mask."""

    def __init__(self, mask2former_root: Optional[str] = None, weights: Optional[str] = None):
        """Build the Mask2Former predictor.

        Args:
            mask2former_root: Mask2Former checkout (default: ``$MASK2FORMER_ROOT``).
            weights: Checkpoint path (default: ``<mask2former_root>/model_final_f07440.pkl``).

        Raises:
            ValueError: If no Mask2Former checkout is given.
        """
        super().__init__()
        root = mask2former_root or os.environ.get("MASK2FORMER_ROOT")
        if not root:
            raise ValueError("Set --mask2former_root or MASK2FORMER_ROOT to a Mask2Former checkout.")
        if root not in sys.path:
            sys.path.append(root)  # mask2former is not pip-installable; import it from the checkout
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.utils.logger import setup_logger
        from mask2former import add_maskformer2_config

        setup_logger()
        setup_logger(name="mask2former")
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
        cfg.merge_from_file(os.path.join(root, CONFIG_REL_PATH))
        cfg.MODEL.WEIGHTS = weights or os.path.join(root, WEIGHTS_FILE)
        cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
        cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
        cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = True
        cfg.freeze()
        self.predictor = DefaultPredictor(cfg)

    def get_stuff_and_sky_mask(self, image: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Masks of one image.

        Args:
            image: ``(H, W, 3)`` BGR image.

        Returns:
            ``(stuff_mask, sky_mask)``, ``(H, W)`` bool: False on "thing" (dynamic object)
            segments and on sky segments respectively.
        """
        panoptic, segments = self.predictor(image)["panoptic_seg"]
        stuff_mask = torch.ones_like(panoptic, dtype=torch.bool)
        sky_mask = torch.ones_like(panoptic, dtype=torch.bool)
        for info in segments:
            if info["isthing"]:
                stuff_mask[panoptic == info["id"]] = False
            if info["category_id"] == COCO_SKY_CATEGORY_ID:
                sky_mask[panoptic == info["id"]] = False
        return stuff_mask, sky_mask

    def forward(self, image: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Alias of :meth:`get_stuff_and_sky_mask`."""
        return self.get_stuff_and_sky_mask(image)


def generate_stuff_and_sky_mask(img: np.ndarray, masker: stuff_masker) -> Tuple[np.ndarray, np.ndarray]:
    """Masks of one BGR image as uint8 (255 = keep, 0 = dynamic object / sky).

    Args:
        img: ``(H, W, 3)`` BGR image.
        masker: A built :class:`stuff_masker`.

    Returns:
        ``(stuff_mask, sky_mask)``, ``(H, W)`` uint8 arrays.
    """
    stuff_mask, sky_mask = masker.get_stuff_and_sky_mask(img)
    return stuff_mask.cpu().numpy().astype(np.uint8) * 255, sky_mask.cpu().numpy().astype(np.uint8) * 255
