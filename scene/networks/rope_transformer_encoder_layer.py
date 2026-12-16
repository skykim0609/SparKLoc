import logging

import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Prefer the CUDA RoPE kernel from CroCo (third_party/mast3r/dust3r/croco). Build it with
# `cd third_party/mast3r/dust3r/croco/models/curope && python setup.py build_ext --inplace`
# (or `python setup.py install` to make `curope` importable env-wide).
# It is imported directly because upstream croco/models/pos_embed.py imports it as `models.curope`,
# which only resolves when the croco directory itself is on sys.path.
try:
    from croco.models.curope import cuRoPE2D as RoPE2D
except ImportError:
    logger.warning("CUDA RoPE2D (croco/models/curope) not built; using the slower PyTorch RoPE2D.")
    from croco.models.pos_embed import RoPE2D

class RoPETransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nheads, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        assert d_model % nheads == 0
        self.nheads = nheads
        self.head_dim = d_model // nheads
        self.d_model = d_model
        self.scale = self.head_dim ** -0.5

        # QKV projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # RoPE2D instance
        self.rope2d = RoPE2D()  # from DUSt3R

    def forward(self, x, positions):
        """
        x:         (B, N, D)
        positions: (B, N, 2) — (row, col) position of each token in the 2D grid
        """
        B, N, D = x.shape
        if len(positions.shape) == 2:
            positions = positions[None].expand(B, -1, -1)
        elif positions.shape[0] != B:
            positions = positions.expand(B, -1, -1)
        positions = positions.contiguous()

        # --- Self-Attention with RoPE ---
        residual = x
        x = self.norm1(x)

        Q = self.q_proj(x).reshape(B, N, self.nheads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).reshape(B, N, self.nheads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).reshape(B, N, self.nheads, self.head_dim).transpose(1, 2)
        # Q, K, V: (B, nheads, N, head_dim)

        # Apply RoPE2D to Q and K only
        Q = self.rope2d(Q, positions)
        K = self.rope2d(K, positions)

        # Attention (fused kernel: same softmax(QK^T * scale) V, without materialising the N x N map)
        out = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout.p if self.training else 0.0,
                                             scale=self.scale)   # (B, nheads, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, D)             # (B, N, D)
        out = self.out_proj(out)

        x = residual + self.dropout(out)

        # --- FFN ---
        x = x + self.dropout(self.ffn(self.norm2(x)))

        return x