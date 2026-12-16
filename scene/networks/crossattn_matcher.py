"""Coarse 2D-3D matching networks (multi-layer fusion + self/cross attention design).

Division of labour:

* ``Coarse2DDecoder`` mixes several DINOv2 layers into one descriptor map at the matching
  grid (image size / ``pool_size``) with ``D_coarse`` channels. It contains no attention:
  the deep layer is projected and resampled, each shallow layer is projected, de-patchified
  (pixel shuffle) and added through a zero-initialised residual conv unit, and the sum goes
  through one more residual conv unit and a 3x3 output conv.
* ``AttentionMatcher2D3D`` contextualises each modality (RoPE2D self-attention on the 2D patch
  grid, plain self-attention on the 3D landmarks) and closes the modality gap with
  cross-attention, then scores patch/landmark pairs by cosine similarity.
* ``Coarse3DDecoder`` projects the learned landmark embeddings to ``D_coarse``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from scene.networks.rope_transformer_encoder_layer import RoPETransformerEncoderLayer

__all__ = ["Coarse2DDecoder", "Coarse3DDecoder", "AttentionMatcher2D3D", "SelfCrossAttentionBlock", "make_grid_positions"]

def bdhw_to_bnd(x : torch.Tensor)->torch.Tensor:
    B, D, H, W = x.shape
    x_out = x.permute(0, 2, 3, 1).reshape(B, H*W, D)
    return x_out

def pass_cross_attention(F1 : torch.Tensor, F2 : torch.Tensor, block : nn.Module):
    new_F1 = block(tgt = F1, memory = F2)
    new_F2 = block(tgt = F2, memory = F1)
    return new_F1, new_F2


def make_grid_positions(grid_hw : Tuple[int, int], device) -> torch.Tensor:
    """Integer (row, col) positions of a row-major patch grid, shaped (1, H*W, 2), for RoPE2D.

    Args:
        grid_hw: (H, W) of the patch grid.
        device: Device of the returned tensor.
    """
    H, W = grid_hw
    grid_y, grid_x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    return torch.stack([grid_y, grid_x], dim=-1).reshape(1, H * W, 2)


class SelfCrossAttentionBlock(nn.Module):
    """One matcher layer: self-attention per modality, then shared-weight cross-attention both ways."""

    def __init__(self, D_coarse : int, num_attn_heads : int = 4, dropout_rate : float = 0.1):
        super().__init__()
        self.D_coarse = D_coarse
        self.num_heads = num_attn_heads

        self.self_attn_block_3d = nn.TransformerEncoderLayer(D_coarse, num_attn_heads, dim_feedforward = D_coarse * 4, dropout = dropout_rate, activation = F.gelu, batch_first=True, norm_first=True)
        self.self_attn_block_2d = RoPETransformerEncoderLayer(D_coarse, num_attn_heads, dim_feedforward= D_coarse * 4 , dropout = dropout_rate)
        self.cross_attn_block = nn.TransformerDecoderLayer(D_coarse, num_attn_heads, dim_feedforward = D_coarse * 4, dropout = dropout_rate, activation = F.gelu, batch_first=True, norm_first=True)

    def forward(self, F_2d : torch.Tensor, F_3d : torch.Tensor, positions : torch.Tensor):
        """
        Args:
            F_2d: (B, N, D) 2D patch features.
            F_3d: (B, M, D) 3D landmark features.
            positions: (1 or B, N, 2) integer (row, col) grid positions of the 2D patches.
        """
        X_2d = self.self_attn_block_2d(F_2d, positions)
        X_3d = self.self_attn_block_3d(F_3d)
        X_2d, X_3d = pass_cross_attention(X_2d, X_3d, self.cross_attn_block)
        return X_2d, X_3d


class ResidualConvUnit(nn.Module):
    """ReLU-conv-ReLU-conv residual unit (3x3), as in DPT's fusion blocks."""

    def __init__(self, channels : int, zero_init_last : bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        if zero_init_last:
            # The unit starts as an identity so a freshly added branch does not disturb the sum.
            nn.init.zeros_(self.conv2.weight)
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(x))
        out = self.conv2(F.relu(out))
        return x + out


class ConvShuffle(nn.Module):
    """1x1 conv to ``C_out * r^2`` channels followed by PixelShuffle(r): a learned de-patchify."""

    def __init__(self, C_in : int, C_out : int, upsample_ratio : int):
        super().__init__()
        self.conv = nn.Conv2d(C_in, C_out * upsample_ratio ** 2, kernel_size=1, stride=1, padding=0)
        self.shuffle = nn.PixelShuffle(upsample_ratio)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))


class Coarse2DDecoder(nn.Module):
    """Fuses DINOv2 layers into a ``D_coarse``-channel descriptor map at the matching grid.

    The last entry of ``layer_indices`` is the deep (identity) layer; the others are shallow
    layers added for sub-token detail. No attention is applied here.
    """

    def __init__(self, D_in : int, D_coarse : int, layer_indices : list[int], pool_size : int = 8,
                 use_shuffle : bool = True, shuffle_ratio : int = 2):
        """
        Args:
            D_in: Channel count of the DINO features.
            D_coarse: Output descriptor dimension.
            layer_indices: DINO layer indices in the order the collector returns them, shallow to deep.
            pool_size: Matching grid stride in pixels (used by callers to derive the target resolution).
            use_shuffle: De-patchify shallow layers with a ConvShuffle before resampling.
            shuffle_ratio: PixelShuffle factor of that de-patchify.
        """
        super(Coarse2DDecoder, self).__init__()
        assert len(layer_indices) >= 1, "At least the deep layer is required"
        self.D_in = D_in
        self.D_coarse = D_coarse
        self.pool_size = pool_size
        self.layer_indices = list(layer_indices)
        n_shallow = len(layer_indices) - 1
        self.input_projs = nn.ModuleList([nn.Conv2d(D_in, D_coarse, kernel_size=1, stride=1, padding=0) for _ in layer_indices])
        self.shallow_ups = nn.ModuleList([ConvShuffle(D_coarse, D_coarse, shuffle_ratio) if use_shuffle else nn.Identity() for _ in range(n_shallow)])
        self.shallow_rcus = nn.ModuleList([ResidualConvUnit(D_coarse, zero_init_last=True) for _ in range(n_shallow)])
        self.fuse_rcu = ResidualConvUnit(D_coarse)
        self.conv_out = nn.Conv2d(D_coarse, D_coarse, kernel_size = 3, stride = 1, padding = 1)

    def forward(self, feats : Union[list[torch.Tensor], torch.Tensor], target_resolution : Tuple[int, int], output_format : str = 'bnd') -> torch.Tensor:
        """
        Args:
            feats: DINO feature maps (B, D_in, h, w), one per entry of ``layer_indices`` (shallow to deep).
            target_resolution: (H, W) of the output patch grid.
            output_format: 'bnd' -> (B, H*W, D_coarse); 'bdhw' -> (B, D_coarse, H, W).
        """
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        assert len(feats) == len(self.layer_indices), f"Expected {len(self.layer_indices)} feature maps, got {len(feats)}"
        H, W = target_resolution
        x = F.interpolate(self.input_projs[-1](feats[-1]), size=(H, W), mode='bilinear', align_corners=False)
        for i in range(len(feats) - 1):
            s = self.shallow_ups[i](self.input_projs[i](feats[i]))
            s = F.interpolate(s, size=(H, W), mode='bilinear', align_corners=False)
            x = x + self.shallow_rcus[i](s)
        x = self.conv_out(self.fuse_rcu(x))
        if output_format == 'bnd':
            x = bdhw_to_bnd(x)
        return x


class AttentionMatcher2D3D(nn.Module):
    """Self + cross attention over 2D patches and 3D landmarks, scored by cosine similarity."""

    def __init__(self, D_coarse : int, softmax_temperature : float = 0.1, num_layers : int = 1, num_heads : int = 4, dropout_rate : float = 0.1):
        super().__init__()
        self.temperature = softmax_temperature
        self.D_coarse = D_coarse
        assert num_layers > 0, "num_layers must be greater than 0"
        self.layers = nn.ModuleList([SelfCrossAttentionBlock(D_coarse, num_heads, dropout_rate) for _ in range(num_layers)])

    def _prepare_2d(self, F_2d : torch.Tensor, grid_hw : Optional[Tuple[int, int]]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Flattens (B, D, H, W) input and resolves the patch grid used for RoPE positions."""
        if F_2d.dim() == 4:
            grid_hw = tuple(F_2d.shape[-2:])
            F_2d = bdhw_to_bnd(F_2d)
        elif grid_hw is None:
            raise ValueError("grid_hw=(H, W) is required when F_2d is given as (B, N, D)")
        B, N, D_coarse = F_2d.shape
        assert D_coarse == self.D_coarse, f"D_coarse mismatch: {D_coarse} != {self.D_coarse}"
        assert N == grid_hw[0] * grid_hw[1], f"N:{N} != H({grid_hw[0]})*W({grid_hw[1]})"
        return F_2d, grid_hw

    def contextualize(self, F_2d : torch.Tensor, F_3d : torch.Tensor, grid_hw : Optional[Tuple[int, int]] = None):
        """
        Runs the self/cross attention stack.

        Args:
            F_2d: (B, N, D_coarse) or (B, D_coarse, H, W) 2D features.
            F_3d: (1 or B, M, D_coarse) 3D features.
            grid_hw: (H, W) patch grid of F_2d; required when F_2d is (B, N, D_coarse).
        Returns:
            (B, N, D_coarse) and (B, M, D_coarse) contextualised features (not normalised).
        """
        F_2d, grid_hw = self._prepare_2d(F_2d, grid_hw)
        B = F_2d.shape[0]
        F_3d_batch = F_3d.expand(B, -1, -1) if F_3d.shape[0] == 1 else F_3d
        positions = make_grid_positions(grid_hw, F_2d.device).expand(B, -1, -1)
        for layer in self.layers:
            F_2d, F_3d_batch = layer(F_2d, F_3d_batch, positions)
        return F_2d, F_3d_batch

    def predict(self, F_2d : torch.Tensor, F_3d : torch.Tensor, grid_hw : Optional[Tuple[int, int]] = None):
        """Contextualises both modalities and returns the cosine similarity logits (B, N, M).

        The attention stack may run under a reduced-precision autocast; the normalisation and the
        similarity are always computed in fp32, since the logits are divided by a small temperature
        downstream and the top-1 / top-2 margins between neighbouring patches are a few tenths of a nat.
        """
        F_2d_res, F_3d_batch = self.contextualize(F_2d, F_3d, grid_hw)
        with torch.autocast(device_type=F_2d_res.device.type, enabled=False):
            F_2d_res = F.normalize(F_2d_res.float(), dim=-1)
            F_3d_batch = F.normalize(F_3d_batch.float(), dim=-1)
            sim_matrix = torch.einsum('bnk,bmk->bnm', F_2d_res, F_3d_batch)
        ret_dict = {
            "sim_matrix" : sim_matrix,
            "softmax_logits" : sim_matrix,
            "F_2d_attn" : F_2d_res,
            "F_3d_attn" : F_3d_batch,
        }
        return ret_dict

    def perform_mnn_matching(self, softmax_logits : torch.Tensor):
        scaled_logits = softmax_logits / self.temperature
        prob_matrix = F.softmax(scaled_logits, dim=-1)  # (B, N, M)
        B, N, M = prob_matrix.shape
        match_scores_12, matches_12 = torch.max(prob_matrix, dim=-1)  # (B, N): best 3D for each 2D patch

        # Softmax in the opposite direction (3D -> 2D)
        prob_matrix_transpose = F.softmax(scaled_logits.transpose(1, 2), dim=-1)  # (B, M, N)
        match_scores_21, matches_21 = torch.max(prob_matrix_transpose, dim=-1)  # (B, M): best 2D for each 3D landmark

        # Mutual nearest neighbours: 2D[n] -> 3D[m] and 3D[m] -> 2D[n], evaluated for all patches at once.
        n_idx = torch.arange(N, device=softmax_logits.device)
        mutual = matches_21.gather(1, matches_12) == n_idx.unsqueeze(0)  # (B, N)
        b_idx, n_sel = torch.nonzero(mutual, as_tuple=True)              # row-major order (b, then n)
        m_sel = matches_12[b_idx, n_sel]

        # Match indices with -1 for non-mutual matches, and scores for mutual matches only
        matches_12_mutual = torch.where(mutual, matches_12, torch.full_like(matches_12, -1))
        matches_21_mutual = torch.full((B, M), -1, dtype=torch.long, device=softmax_logits.device)
        matches_21_mutual[b_idx, m_sel] = n_sel                            # each landmark is mutual with at most one patch
        match_scores = torch.where(mutual, match_scores_12, torch.zeros_like(match_scores_12))
        mutual_matches = list(zip(b_idx.tolist(), n_sel.tolist(), m_sel.tolist()))
        ret_dict = {
            "matches_12": matches_12_mutual, # (B, N), -1 at non-match
            "matches_21": matches_21_mutual, # (B, M), -1 at non-mutual matches
            "mutual_matches": mutual_matches, # list of (batch_idx, 2d_idx, 3d_idx) tuples for mutual matches
            "match_scores": match_scores,  # (B, N), only non-zero for mutual matches
            "prob_matrix": prob_matrix, # (B, N, M),softmax matrix
            "match_scores_12": match_scores_12, # (B, N), match scores for 2D -> 3D. Full scores including non-mutual matches
            "match_scores_21": match_scores_21, # (B, M), match scores for 3D -> 2D. Full scores including non-mutual matches
        }
        return ret_dict

    def perform_2d3d_matching(self, F_2d : torch.Tensor, F_3d : torch.Tensor, grid_hw : Optional[Tuple[int, int]] = None, include_preparation : bool = False):
        """
        Mutual nearest neighbour (MNN) matching between 2D patches and 3D landmarks.

        args:
            F_2d : (B, N, D_coarse) or (B, D_coarse, H, W) 2D features
            F_3d : (1 or B, M, D_coarse) 3D features
            grid_hw : (H, W) patch grid of F_2d; required when F_2d is (B, N, D_coarse)
        returns:
            dict from perform_mnn_matching, plus the predict dict when include_preparation is set
        """
        prediction_dict = self.predict(F_2d, F_3d, grid_hw)
        ret_dict = self.perform_mnn_matching(prediction_dict["softmax_logits"])
        if include_preparation:
            ret_dict.update(prediction_dict)
        return ret_dict

    def forward(self, F_2d : torch.Tensor, F_3d : torch.Tensor, grid_hw : Optional[Tuple[int, int]] = None, include_preparation : bool = False):
        return self.perform_2d3d_matching(F_2d, F_3d, grid_hw, include_preparation)


class Coarse3DDecoder(nn.Module):
    """Projects landmark embeddings (D_emb) into the matching space (D_coarse).

    The landmark embeddings are free parameters, so no positional encoding of the 3D
    positions is applied here.
    """

    def __init__(self, D_emb : int, D_coarse : int):
        super(Coarse3DDecoder, self).__init__()
        self.D_emb = D_emb
        self.D_coarse = D_coarse
        if self.D_emb != self.D_coarse:
            self.proj = nn.Linear(self.D_emb, self.D_coarse)
        else:
            self.proj = nn.Identity()

    def forward(self, x_feat : torch.Tensor) -> torch.Tensor:
        return self.proj(x_feat) # (B, N, D_coarse)
