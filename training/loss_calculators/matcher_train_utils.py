import torch
import torch.nn.functional as F
import torchvision.transforms as T
from typing import List, Optional, Tuple

__all__ = [
    "compute_sparse_two_way_loss",
    "build_dense_match_targets",
    "compute_dense_two_way_loss",
    "build_appearance_augmentations",
    "apply_transform",
]


def build_appearance_augmentations(strength: float = 1.0) -> T.Compose:
    """
    Build photometric augmentations that alter appearance only.
    No geometric transforms are used (no flip/crop/resize/rotation).
    """
    s = max(0.0, float(strength))
    return T.Compose([
        T.RandomApply([T.ColorJitter(
            brightness=0.4 * s,
            contrast=0.4 * s,
            saturation=0.20 * s,
            hue=0.1 * s,
        )], p=0.80),
        T.RandomGrayscale(p=0.05 * min(1.0, s)),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0 + 0.5 * s))], p=0.20),
        T.RandomAdjustSharpness(sharpness_factor=1.5 * s, p=0.25),
        T.RandomAutocontrast(p=min(0.2 * s, 1.0)),
    ])


def apply_transform(image: torch.Tensor, transform: T.Compose) -> torch.Tensor:
    """
    Apply appearance-only augmentation to image tensor(s).
    image: (3, H, W) or (B, 3, H, W), expected in [0, 1].
    """
    if transform is None:
        return image

    if image.dim() == 3:
        return transform(image).clamp(0.0, 1.0)

    if image.dim() != 4:
        raise ValueError(f"Expected image shape (3,H,W) or (B,3,H,W), got {tuple(image.shape)}")

    aug = [transform(image[b]).clamp(0.0, 1.0) for b in range(image.shape[0])]
    return torch.stack(aug, dim=0)

def compute_sparse_two_way_loss(logits: torch.Tensor, gt_matches: List[torch.Tensor]) -> torch.Tensor:
    """
    Computes Symmetric Cross Entropy Loss only on positive GT matches.
    
    Args:
        logits (Tensor): (B, N, M) Raw logits (before softmax). 
                         Usually scaled by temperature (sim / temp).
        gt_matches (List[Tensor]): A list of length B. 
                                   Each element is a (K, 2) Tensor of [idx2d, idx3d] pairs.
                                   Example: gt_matches[0] = [[0, 5], [1, 20], ...]

    Returns:
        loss (Tensor): Scalar loss averaged over the batch.
    """
    B, N, M = logits.shape
    total_loss = 0.0
    valid_batches = 0

    for b in range(B):
        matches = gt_matches[b] # (K, 2)
        if matches.shape[0] == 0:
            continue
            
        # Unpack indices for the current batch
        # idx2d: Indices of 2D queries that have a match
        # idx3d: Indices of 3D keys that are the ground truth match
        idx2d = matches[:, 0] # shape (K,)
        idx3d = matches[:, 1] # shape (K,)
        
        cur_logits = logits[b] # (N, M)

        # --- 1. Loss 2D -> 3D (Row-wise) ---
        # "Given these specific 2D rows, classify which 3D column is the correct match."
        # We slice only the rows that have a match.
        # Input: (K, M) -> Softmax will be applied over dimension 1 (M classes)
        # Target: (K,) -> The correct column index [0, M-1]
        logits_row = cur_logits[idx2d] 
        loss_2d = F.cross_entropy(logits_row, idx3d)

        # --- 2. Loss 3D -> 2D (Column-wise) ---
        # "Given these specific 3D columns, classify which 2D row is the correct match."
        # We slice only the columns that have a match.
        # Input: (N, K) -> Transpose to (K, N) so 'N' becomes the class dimension.
        # Target: (K,) -> The correct row index [0, N-1]
        logits_col = cur_logits[:, idx3d].t() # (K, N)
        loss_3d = F.cross_entropy(logits_col, idx2d)

        # Symmetric Average
        total_loss += (loss_2d + loss_3d) / 2.0
        valid_batches += 1

    if valid_batches > 0:
        return total_loss / valid_batches
    else:
        # Return zero loss with grad attached to avoid DDP errors if indices are empty
        return logits.sum() * 0.0


def build_dense_match_targets(vis_idxs: torch.Tensor, uv_vis: torch.Tensor, M: int, grid_hw: Tuple[int, int], ds: int,
                              neutral_radius_px: float, soft_targets: bool) -> Optional[dict]:
    """Builds the targets of the dense two-way matching loss for one image.

    Every visible landmark is a positive of the patch containing its projection (several landmarks
    may share a patch). Samples the features cannot separate from a target are marked *neutral*
    and excluded from the softmax denominators: for a patch, the other visible landmarks projecting
    within ``neutral_radius_px`` of its centre; for a landmark, the patches whose centre lies within
    ``neutral_radius_px`` of its projection but that carry no target weight.

    Args:
        vis_idxs: (K,) landmark indices visible in this image.
        uv_vis: (K, 2) their projections in pixels (u, v).
        M: Number of landmarks (columns of the logits).
        grid_hw: (Hout, Wout) patch grid.
        ds: Patch size in pixels.
        neutral_radius_px: Radius of the neutral zone around each target, in pixels.
        soft_targets: Landmark -> patch targets are bilinear weights over the four nearest patch
            centres (encodes the sub-patch position) instead of a one-hot on the containing patch.

    Returns:
        None when there is no visible landmark, otherwise a dict with
        ``row_patches`` (U,) unique positive patches, ``row_pos`` (U, M) bool, ``row_neutral`` (U, M) bool,
        ``col_idxs`` (K,) landmark indices, ``col_w`` (K, N) target weights summing to one per row,
        ``col_neutral`` (K, N) bool.
    """
    K = vis_idxs.numel()
    if K == 0:
        return None
    device = uv_vis.device
    Hout, Wout = grid_hw
    N = Hout * Wout
    half = (ds - 1) / 2.0
    u, v = uv_vis[:, 0], uv_vis[:, 1]
    pu = torch.clamp((u / ds).floor().long(), 0, Wout - 1)
    pv = torch.clamp((v / ds).floor().long(), 0, Hout - 1)
    patch = pv * Wout + pu                                                       # (K,) containing patch

    # Patch centres and landmark-to-centre distances (K, N)
    cu = torch.arange(Wout, device=device, dtype=torch.float32) * ds + half
    cv = torch.arange(Hout, device=device, dtype=torch.float32) * ds + half
    centres = torch.stack(torch.meshgrid(cv, cu, indexing="ij"), dim=-1).reshape(N, 2)[:, [1, 0]]  # (N, 2) as (u, v)
    dist = torch.cdist(uv_vis, centres)                                           # (K, N)

    # Landmark -> patch targets
    col_w = torch.zeros(K, N, device=device)
    if soft_targets:
        x, y = (u - half) / ds, (v - half) / ds                                   # continuous patch coordinates
        i0, j0 = x.floor(), y.floor()
        fx, fy = x - i0, y - j0
        idx4, w4 = [], []
        for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ii = torch.clamp(i0.long() + di, 0, Wout - 1)
            jj = torch.clamp(j0.long() + dj, 0, Hout - 1)
            idx4.append(jj * Wout + ii)
            w4.append(w)
        col_w.scatter_add_(1, torch.stack(idx4, dim=1), torch.stack(w4, dim=1))
        col_w = col_w / col_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    else:
        col_w[torch.arange(K, device=device), patch] = 1.0
    col_neutral = (dist < neutral_radius_px) & (col_w <= 0)

    # Patch -> landmark targets over the unique positive patches
    row_patches, inv = torch.unique(patch, return_inverse=True)
    U = row_patches.numel()
    row_pos = torch.zeros(U, M, dtype=torch.bool, device=device)
    row_pos[inv, vis_idxs] = True
    row_neutral = torch.zeros(U, M, dtype=torch.bool, device=device)
    row_neutral[:, vis_idxs] = dist[:, row_patches].t() < neutral_radius_px       # (U, K): visible landmarks near the patch centre
    row_neutral &= ~row_pos
    return {"row_patches": row_patches, "row_pos": row_pos, "row_neutral": row_neutral,
            "col_idxs": vis_idxs, "col_w": col_w, "col_neutral": col_neutral}


def compute_dense_two_way_loss(logits: torch.Tensor, targets: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
                               grid_hw: Tuple[int, int], ds: int, neutral_radius_px: float = 14.0,
                               soft_targets: bool = True) -> torch.Tensor:
    """Symmetric matching loss that allows several landmarks per patch and ignores near-duplicates.

    Patch -> landmark: multi-positive InfoNCE, ``-log sum_{m in P_n} softmax(logits[n])[m]`` with the
    neutral landmarks removed from the denominator. Landmark -> patch: cross-entropy against the
    (soft) patch target with the neutral patches removed from the denominator.

    Args:
        logits: (B, N, M) temperature-scaled logits.
        targets: Per batch item ``(vis_idxs (K,), uv_vis (K, 2))`` from the dense pseudo ground truth.
        grid_hw: (Hout, Wout) patch grid.
        ds: Patch size in pixels.
        neutral_radius_px: See :func:`build_dense_match_targets`.
        soft_targets: See :func:`build_dense_match_targets`.

    Returns:
        Scalar loss averaged over the batch items that have visible landmarks.
    """
    B, N, M = logits.shape
    total_loss = 0.0
    valid_batches = 0
    for b in range(B):
        tgt = build_dense_match_targets(targets[b][0], targets[b][1], M, grid_hw, ds, neutral_radius_px, soft_targets) if targets[b] is not None else None
        if tgt is None:
            continue
        cur = logits[b]                                                           # (N, M)

        # --- Patch -> landmark (rows) ---
        rows = cur[tgt["row_patches"]]                                            # (U, M)
        pos_lse = torch.logsumexp(rows.masked_fill(~tgt["row_pos"], float("-inf")), dim=1)
        den_lse = torch.logsumexp(rows.masked_fill(tgt["row_neutral"], float("-inf")), dim=1)
        loss_2d = (den_lse - pos_lse).mean()

        # --- Landmark -> patch (columns) ---
        cols = cur[:, tgt["col_idxs"]].t()                                        # (K, N)
        den = torch.logsumexp(cols.masked_fill(tgt["col_neutral"], float("-inf")), dim=1, keepdim=True)
        loss_3d = (tgt["col_w"] * (den - cols)).sum(dim=1).mean()

        total_loss += (loss_2d + loss_3d) / 2.0
        valid_batches += 1

    if valid_batches > 0:
        return total_loss / valid_batches
    return logits.sum() * 0.0
