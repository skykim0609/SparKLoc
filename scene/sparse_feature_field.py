import torch
import torch.nn as nn

from arguments import EncDecParams, MatcherOptParams
from scene.networks.crossattn_matcher import Coarse3DDecoder

class SparseFeatureField(nn.Module):
    def __init__(self, D_emb : int, enc_dec_params : EncDecParams, matcher_opt_params : MatcherOptParams):
        super(SparseFeatureField, self).__init__()
        self.coarse3d_decoder = Coarse3DDecoder(D_emb, enc_dec_params.D_coarse)
        self.register_buffer("key_gs_idxs", torch.empty(0, dtype=torch.long))
        self.F_3D = torch.nn.Parameter(torch.randn(0, D_emb).requires_grad_(True))
        self.register_buffer("med_depth", torch.empty(0, dtype=torch.float32))
    
    def setup_sparse_features(self, key_gs_idxs : torch.Tensor, med_depth : torch.Tensor):
        device = next(self.parameters()).device
        self.key_gs_idxs = key_gs_idxs.long().to(device)
        self.med_depth = med_depth.to(device)
        self.F_3D = torch.nn.Parameter(torch.randn(key_gs_idxs.shape[0], self.D_emb, device=device).requires_grad_(True))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Resize F_3D to match the checkpoint before the default loading logic
        f3d_key = prefix + "F_3D"
        if f3d_key in state_dict and state_dict[f3d_key].shape != self.F_3D.shape:
            self.F_3D = torch.nn.Parameter(torch.empty_like(state_dict[f3d_key]))
        key_gs_idxs_key = prefix + "key_gs_idxs"
        if key_gs_idxs_key in state_dict and state_dict[key_gs_idxs_key].shape != self.key_gs_idxs.shape:
            self.key_gs_idxs = torch.empty(state_dict[key_gs_idxs_key].shape[0], dtype=torch.long)
        med_depth_key = prefix + "med_depth"
        if med_depth_key in state_dict and state_dict[med_depth_key].shape != self.med_depth.shape:
            self.med_depth = torch.empty_like(state_dict[med_depth_key]).to(next(self.parameters()).device)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

        # Backward compatibility: older checkpoints may not store med_depth.
        if med_depth_key not in state_dict:
            missing_keys[:] = [k for k in missing_keys if k != med_depth_key]

    @property 
    def N_k(self):
        return self.key_gs_idxs.shape[0]

    @property 
    def D_emb(self):
        return self.coarse3d_decoder.D_emb

    def forward(self, x_3d : torch.Tensor):
        """Returns the (1, N_k, D_coarse) landmark features.

        Args:
            x_3d: (N_k, 3) landmark positions. Unused: the landmark embeddings are free
                parameters.
        """
        F_3D = self.coarse3d_decoder(self.F_3D.unsqueeze(0))
        return F_3D