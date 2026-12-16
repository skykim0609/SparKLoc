import torch
from torch import nn
from typing import Optional, Union

from arguments import EncDecParams, MatcherOptParams
from .crossattn_matcher import Coarse2DDecoder, AttentionMatcher2D3D

from scene.sparse_feature_field import SparseFeatureField
import logging

logger = logging.getLogger(__name__)

__all__ = ["NetOptimizer", "Coarse2DOptimizer", "Sparse3DOptimizer", "AttnMatcherOptimizer"]

class NetOptimizer:
    def __init__(self,  name : str, device, network : nn.Module, lr : float, milestones : Optional[list[int]], checkpoint : Optional[str] = None,
                 start_factor = 0.05, warmup_iters = 100, lr_decay = 0.33):
        self.name = name
        self.device = device
        self.network = network.to(device)
        self.lr = lr
        self.milestones = milestones
        self.start_factor = start_factor
        self.warmup_iters = warmup_iters
        self.lr_decay = lr_decay
        self.optimizer = None
        self.scheduler = None
        self._rebuild_optimizer_and_scheduler()
        self.iteration = 0
        self.epoch = 1
        if checkpoint:
            self.load_state_dict(checkpoint)

    def _rebuild_optimizer_and_scheduler(self):
        params = list(self.network.parameters())
        if not params:
            # Network has no trainable parameters (e.g. a sparse field before setup_sparse_features).
            self.optimizer = None
            self.scheduler = None
            return
        self.optimizer = torch.optim.Adam(params, lr=self.lr, eps=1e-15)
        if self.milestones:
            # milestones in param are counted from initial iteration
            self.scheduler = torch.optim.lr_scheduler.ChainedScheduler([
                torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=self.start_factor, total_iters=self.warmup_iters),
                torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=self.milestones, gamma=self.lr_decay)
            ])
        else:
            self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=self.start_factor, total_iters=self.warmup_iters)

    def deactivate_gradient(self):
        for param in self.network.parameters():
            param.requires_grad = False
        self.network = self.network.eval()

    def activate_gradient(self):
        for param in self.network.parameters():
            param.requires_grad = True
        self.network = self.network.train()

    def step(self, zero_grad = True, epoch_update = False, scheduler_update = True):
        if self.optimizer is not None:
            self.optimizer.step()
            if scheduler_update:
                self.scheduler.step()
            if zero_grad:
                self.optimizer.zero_grad(set_to_none = True)
        self.iteration += 1
        if epoch_update: self.epoch += 1

    def save_state(self, checkpoint_path : str):
        state = {
            'iteration': self.iteration,
            'model_state_dict': self.network.state_dict(),
            'epoch': self.epoch,
        }
        if self.optimizer is not None:
            state['optimizer_state_dict'] = self.optimizer.state_dict()
            state['scheduler_state_dict'] = self.scheduler.state_dict()
        torch.save(state, checkpoint_path)

    def load_state_dict(self, checkpoint : Union[str, None]):
        if isinstance(checkpoint, str):
            checkpoint = torch.load(checkpoint, map_location=self.device, weights_only= False)
        self.network.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer is not None and 'optimizer_state_dict' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception as e:
                logger.warning(f"Error occurred while load_state_dict optimizer : {e}.")
                logger.warning("Optimizer states are uninitialized.")
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.iteration = checkpoint['iteration']
        self.epoch = checkpoint['epoch']
        logger.info(f"{self.name} : Loaded state_dict. Resumed from iteration {self.iteration}")

class Coarse2DOptimizer(NetOptimizer):
    def __init__(self, D_pre , enc_dec_params : EncDecParams, matcher_opt_params : MatcherOptParams, device='cuda', checkpoint: Union[str, None] = None):
        # DinoCollector returns the layers in this order: shallow fusion layers first, the deep layer last.
        layer_indices = [*enc_dec_params.dino_shallow_layers, enc_dec_params.vit_layer_index]
        network = Coarse2DDecoder(D_pre, enc_dec_params.D_coarse, layer_indices, enc_dec_params.downsample_rate,
                                  use_shuffle=enc_dec_params.fusion_use_shuffle)
        super(Coarse2DOptimizer, self).__init__("DinoToDescOptimizer", device, network, matcher_opt_params.coarse_lr, matcher_opt_params.coarse_lr_steps,
                                                    checkpoint=checkpoint, lr_decay = matcher_opt_params.coarse_lr_decay)

class Sparse3DOptimizer(NetOptimizer):
    def __init__(self, enc_dec_params : EncDecParams, matcher_opt_params : MatcherOptParams,  
                   device = 'cuda', checkpoint: Union[str, None] = None):
        D_emb = enc_dec_params.D_coarse if enc_dec_params.D_emb_3D < 0 else enc_dec_params.D_emb_3D
        module = SparseFeatureField(D_emb, enc_dec_params, matcher_opt_params).to(device)
        super(Sparse3DOptimizer, self).__init__("Sparse3DOptimizer", device, module, matcher_opt_params.coarse_lr, matcher_opt_params.coarse_lr_steps,
                                                    checkpoint=checkpoint, lr_decay = matcher_opt_params.coarse_lr_decay)

    def setup_sparse_features(self, key_gs_idxs: torch.Tensor, med_depth: torch.Tensor):
        self.network.setup_sparse_features(key_gs_idxs, med_depth)
        self.network = self.network.to(self.device)
        self._rebuild_optimizer_and_scheduler()

class AttnMatcherOptimizer(NetOptimizer):
    def __init__(self, matcher_opt : MatcherOptParams, encdec_params : EncDecParams, device = 'cuda', checkpoint : Optional[str] = None):
        matcher = AttentionMatcher2D3D(encdec_params.D_coarse,
            softmax_temperature = encdec_params.softmax_temperature, num_layers = encdec_params.num_cross_attn_layers, num_heads = encdec_params.matcher_attn_heads,
            dropout_rate = encdec_params.dropout_rate)
        super(AttnMatcherOptimizer, self).__init__('AttnMatcherOptimizer', device, matcher, matcher_opt.matcher_lr, matcher_opt.matcher_lr_steps, checkpoint=checkpoint)
