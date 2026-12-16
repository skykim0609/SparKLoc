import torch
import os

from typing import Tuple

from fm_models.dinov2 import vits
from fm_models.dinov2.dinov2 import DinoVisionTransformer

import torchvision.transforms as transforms
import re
import logging

logger = logging.getLogger(__name__)

__all__ = [
    "load_dinov2_encoder",
    "make_transform",
    "load_dinov2_model",
]

name_to_args = {"vitl" : "vit_large", "vitb" : "vit_base", "vitg" : "vit_giant2", "vits" :"vit_small"}

def make_transform(H: int, W: int, patch_size: int = 14) -> transforms.Compose:
    """Input transform of the DINOv2 backbone.

    Args:
        H, W: Input image size; it is resized down to a multiple of ``patch_size``.
        patch_size: ViT patch size.

    Returns:
        Transform for a ``(3, H, W)`` image in [0, 1]: resize, then ImageNet normalisation.
    """
    Hr, Wr = (H // patch_size) * patch_size, (W // patch_size) * patch_size
    resize = transforms.Resize((Hr, Wr), antialias=True)
    normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    return transforms.Compose([resize, normalize])


def load_dinov2_encoder(checkpoint_path : str, img_size : int = 518,
                        device ='cuda', eval : bool = True)->Tuple[DinoVisionTransformer, int]:
    chk_filename = os.path.basename(checkpoint_path)
    pattern = r"dinov2_([a-zA-Z]+)(\d+)_reg(\d+)_"
    pattern_no_reg = r"dinov2_([a-zA-Z]+)(\d+)_"
    match = re.search(pattern, chk_filename)
    match_no_reg = re.search(pattern_no_reg, chk_filename)
    if match:
        key = match.group(1)
        patch_size = int(match.group(2))
        n_reg_tokens = int(match.group(3))
    elif match_no_reg:
        key = match_no_reg.group(1)
        patch_size = int(match_no_reg.group(2))
        n_reg_tokens = 0
    else:
        raise ValueError(f"Cannot infer the DINOv2 architecture from the checkpoint name: {checkpoint_path}")
    if key not in name_to_args:
        raise ValueError(f"Unsupported DINOv2 ViT type '{key}' (supported: {sorted(name_to_args)})")
    logger.info(f"Loading DINOv2 {key}/{patch_size} ({n_reg_tokens} register tokens) from {checkpoint_path}")
    dinov2_model = vits[name_to_args[key]](img_size=img_size, patch_size=patch_size, init_values=1.0, ffn_layer="mlp", block_chunks=0, num_register_tokens=n_reg_tokens)
    dinov2_weights = torch.load(checkpoint_path, map_location=torch.device(device), weights_only=False)
    dinov2_model.load_state_dict(dinov2_weights)
    dinov2_model = dinov2_model.to(device)
    if eval:
        dinov2_model = dinov2_model.eval()
    D_embed = dinov2_model.embed_dim
    return dinov2_model, D_embed


def find_dinov2_checkpoint(dinov2_dir: str, vit_type: str) -> str:
    """Find the DINOv2 checkpoint for ``vit_type``, preferring the register-token (``reg4``) version.

    Args:
        dinov2_dir: Folder holding the official DINOv2 checkpoints
            (e.g. ``dinov2_vits14_reg4_pretrain.pth``, ``dinov2_vits14_pretrain.pth``).
        vit_type: Backbone size as in the checkpoint names (``vits``, ``vitb``, ``vitl``, ``vitg``).

    Returns:
        Path of the ``reg4`` checkpoint, or of the checkpoint without registers when only that one exists.

    Raises:
        FileNotFoundError: If no checkpoint for ``vit_type`` is found.
    """
    pattern = re.compile(rf"^dinov2_{re.escape(vit_type.lower())}\d+_(reg\d+_)?pretrain\.pth$")
    candidates = sorted(f for f in os.listdir(dinov2_dir) if pattern.match(f.lower()))
    with_reg = [f for f in candidates if "_reg" in f.lower()]
    if with_reg:
        return os.path.join(dinov2_dir, with_reg[0])
    if candidates:
        logger.warning(f"No register-token (reg4) DINOv2 checkpoint for '{vit_type}' in {dinov2_dir}; "
                       f"falling back to {candidates[0]}. The released matchers are trained on reg4 features.")
        return os.path.join(dinov2_dir, candidates[0])
    raise FileNotFoundError(f"Could not find a DINOv2 checkpoint matching vit_type '{vit_type}' in {dinov2_dir}")


def load_dinov2_model(encdec_params, device):
    """Load the frozen DINOv2 encoder named by ``encdec_params`` (``fm_checkpoint_dir``, ``vit_type``).

    Args:
        encdec_params: Encoder/decoder parameters.
        device: Device to load the model on.

    Returns:
        The DINOv2 model in eval mode and its patch size.
    """
    dinov2_path = find_dinov2_checkpoint(encdec_params.fm_checkpoint_dir, encdec_params.vit_type)

    # Load the model
    dinov2_model, D_feat = load_dinov2_encoder(dinov2_path, device=device)
    dinov2_model = dinov2_model.eval()
    patch_size = dinov2_model.patch_size
    return dinov2_model, patch_size
