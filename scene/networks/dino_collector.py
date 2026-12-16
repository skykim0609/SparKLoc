import torch
import torch.nn as  nn
from typing import Optional, List

class DinoCollector(nn.Module):
    """
    A wrapper class for Vision Transformer to extract intermediate layer features.
    """
    def __init__(self, model, layer_indices : list):
        super().__init__()
        self.vit_model = model.eval()
        self.layer_indices = layer_indices

    def forward(self, x_preprocessed : torch.Tensor, indices : Optional[List[int]] = None):
        """
        x_preprocessed : (b, C, H, W) torch tensor
        """
        if indices is not None:
            layer_indices = indices
        else:
            layer_indices = self.layer_indices
        rets = self.vit_model.get_intermediate_layers(x_preprocessed, n=layer_indices, reshape = True, norm=True, return_class_token = False)
        feat_list = [ret for ret in rets]
        return feat_list