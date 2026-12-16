#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np
from gs_utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import tinycudann as tcnn
from simple_knn._C import distCUDA2
from gs_utils.graphics_utils import BasicPointCloud
from gs_utils.general_utils import strip_symmetric, build_scaling_rotation
from scene.cameras import Camera

from fgs_loc_utils.geometry_utils import project_points
from diff_gauss import SparseGaussianAdam
import logging

logger = logging.getLogger(__name__)


class ACTDecoder(nn.Module):
    """Affine colour transform decoder: ``(l_app, direction) -> (gamma [3x3], beta [3])``.

    The viewing direction is encoded with real SH up to ``sh_degree`` (tiny-cuda-nn, DC band
    dropped) and weighted per Gaussian; a one-hidden-layer MLP whose last layer starts at zero
    maps ``[l_app, weighted encoding]`` to 12 numbers, so training starts from
    ``gamma = I, beta = 0``.
    """

    def __init__(self, sh_degree : int, dim_l_app : int, D_hidden : int = 64):
        """Build the decoder.

        Args:
            sh_degree: SH degree of the direction encoding.
            dim_l_app: Size of the per-image appearance latent.
            D_hidden: Hidden width of the MLP.
        """
        super(ACTDecoder, self).__init__()
        self.sh_degree = sh_degree
        self.dim_l_app = dim_l_app
        self.direction_encoding = tcnn.Encoding(
            n_input_dims=3,
            encoding_config={
                "otype": "SphericalHarmonics",
                "degree": self.sh_degree + 1
            },
        )
        self.act_network = nn.Sequential(
            nn.Linear(self.direction_encoding.n_output_dims - 1 + self.dim_l_app, D_hidden),
            nn.ReLU(),
            nn.Linear(D_hidden, 12),
        )
        torch.nn.init.zeros_(self.act_network[-1].weight)
        torch.nn.init.zeros_(self.act_network[-1].bias)

    def get_dir_enc_weighted(self, dir_pp : torch.Tensor, sh_coeffs : Optional[torch.Tensor] = None) -> torch.Tensor:
        """SH encoding (without the DC band) of unit directions, times the per-Gaussian weights."""
        dir_enc = self.direction_encoding.forward(dir_pp.half())
        dir_enc = dir_enc[..., 1:].float()
        if sh_coeffs is not None:
            dir_enc = dir_enc * sh_coeffs
        return dir_enc

    def forward(self, l_app : torch.Tensor, dir_pp : torch.Tensor, sh_coeffs : Optional[torch.Tensor] = None)->Tuple[torch.Tensor, torch.Tensor]:
        """Decode the per-Gaussian affine colour transform.

        Args:
            l_app: (dim_l_app,) appearance latent.
            dir_pp: (N, 3) unit camera-to-Gaussian directions.
            sh_coeffs: (N, n_enc) per-Gaussian encoding weights.

        Returns:
            gamma (N, 3, 3) and beta (N, 3).
        """
        dir_enc_w = self.get_dir_enc_weighted(dir_pp, sh_coeffs)
        N = dir_enc_w.shape[0]
        if len(l_app.shape) == 1:
            l_app = l_app.unsqueeze(0)
        l_app_rep = l_app.repeat(N, 1).float()
        input = torch.cat((l_app_rep, dir_enc_w), dim=1)
        act = self.act_network.forward(input).float()
        gamma = act[:, :9].view(N, 3, 3) + torch.eye(3, device=dir_pp.device, dtype=dir_pp.dtype).unsqueeze(0)
        beta = act[:, 9:].view(N, 3)
        return gamma, beta

class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = F.normalize

    def __init__(self, sh_degree, dim_l_app : int, device = torch.device('cuda'), act_hidden_dim : int = 64,
                 use_sh_coeffs : bool = False):
        self.max_sh_degree = sh_degree
        self.device = device
        self.dim_l_app = dim_l_app
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._dummy_variable = nn.Parameter(torch.empty((0, 1), device=self.device).requires_grad_(True))
        self.c_base : torch.empty(0) # inv_sigmoid(Base colors) per Gaussian primitives
        self.max_radii2D = torch.empty(0)
        self.max_influence_accum = torch.empty(0) # Running max of per-Gaussian influence for pruning
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.using_sparse_adam = False
        self.optimizer_net = None # ACT Decoder optimizer
        self.scheduler_net = None # ACT Decoder scheduler
        self.optimizer_app = None # Appearance embedding optimizer
        self.scheduler_app = None # Appearance embedding scheduler
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()
        self.l_apps = torch.empty(0) # Per-image appearance embedding
        self.l_app_mapping : dict[str, int] = {} # Image name - to - l_app index mapping
        self.sh_coeffs : torch.empty(0) # Optional Directional coefficients
        self.use_sh_coeffs = use_sh_coeffs
        self.act_decoder = ACTDecoder(sh_degree, dim_l_app, D_hidden = act_hidden_dim).to(self.device)
        self.dim_sh_coeffs = self.act_decoder.direction_encoding.n_output_dims - 1
    
    def get_l_app_idx(self, camera : Camera):
        return self.l_app_mapping.get(camera.image_name, None)

    def compute_color(self, camera : Camera, use_l_app : bool = True, gs_mask  : Optional[torch.Tensor] = None):
        if gs_mask is not None:
            if gs_mask.numel() == 0:
                return None
            elif gs_mask.sum() == 0:
                return None
        xyz = self.get_xyz if gs_mask is None else self.get_xyz[gs_mask]
        N = xyz.shape[0]
        dir_pp = xyz - camera.camera_center.repeat((N, 1))
        dir_pp_normalized = F.normalize(dir_pp, dim=1)
        # Get the l_app for this camera
        l_app_idx = self.get_l_app_idx(camera)
        if l_app_idx is not None and use_l_app:
            l_app = self.l_apps[l_app_idx]
        else:
            l_app = torch.zeros((self.dim_l_app,), device = self.device)
        sh_coeffs = self.sh_coeffs[gs_mask] if gs_mask is not None and self.use_sh_coeffs else self.sh_coeffs if self.use_sh_coeffs else None
        gamma, beta = self.act_decoder.forward(l_app, dir_pp_normalized, sh_coeffs)
        c_base = torch.sigmoid(self.c_base[gs_mask]) if gs_mask is not None else torch.sigmoid(self.c_base)
        return torch.matmul(gamma, c_base.unsqueeze(-1)).squeeze(-1) + beta

    @property
    def N(self):
        return len(self._xyz)

    def __repr__(self):
        s = f"GaussianModel with {self.N} points."
        return s

    def capture(self):
        return (
            self._xyz,
            self._scaling,
            self._rotation,
            self._opacity,
            self.c_base,
            self.sh_coeffs if self.use_sh_coeffs else None,
            self.l_apps,
            self.l_app_mapping,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.act_decoder.state_dict(),
            self.optimizer_net.state_dict(),
            self.scheduler_net.state_dict(),
            self.optimizer_app.state_dict() if self.optimizer_app is not None else None,
            self.scheduler_app.state_dict() if self.scheduler_app is not None else None,
        )

    def restore(self, attributes, training_args):
        # 17-entry checkpoints carry no appearance-embedding optimizer state
        if len(attributes) == 17:
            (self._xyz,
             self._scaling,
             self._rotation,
             self._opacity,
             self.c_base,
             sh_coeffs_restored,
             l_apps_restored,
             self.l_app_mapping,
             self.max_radii2D,
             xyz_gradient_accum,
             denom,
             opt_dict,
             self.spatial_lr_scale,
             act_decoder_state_dict,
             opt_net_dict,
             scheduler_net_dict,
             ) = attributes
            opt_app_dict = None
            scheduler_app_dict = None
        elif len(attributes) == 18:
            (self._xyz,
             self._scaling,
             self._rotation,
             self._opacity,
             self.c_base,
             sh_coeffs_restored,
             l_apps_restored,
             self.l_app_mapping,
             self.max_radii2D,
             xyz_gradient_accum,
             denom,
             opt_dict,
             self.spatial_lr_scale,
             act_decoder_state_dict,
             opt_net_dict,
             scheduler_net_dict,
             opt_app_dict,
             scheduler_app_dict,
             ) = attributes

        # _dummy_variable is intentionally not serialized; reinitialize by current Gaussian count.
        self._dummy_variable = nn.Parameter(torch.zeros((self._xyz.shape[0], 1), device=self.device).requires_grad_(True))

        if self.use_sh_coeffs and sh_coeffs_restored is not None:
            self.sh_coeffs = sh_coeffs_restored
        # Ensure l_apps is a Parameter if it was restored
        if l_apps_restored is not None and len(l_apps_restored) > 0:
            if not isinstance(l_apps_restored, nn.Parameter):
                self.l_apps = nn.Parameter(l_apps_restored.requires_grad_(True))
            else:
                self.l_apps = l_apps_restored
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.act_decoder.load_state_dict(act_decoder_state_dict)
        self.optimizer.load_state_dict(opt_dict)
        self.optimizer_net.load_state_dict(opt_net_dict)
        self.scheduler_net.load_state_dict(scheduler_net_dict)
        if self.optimizer_app is not None and opt_app_dict is not None:
            self.optimizer_app.load_state_dict(opt_app_dict)
        if self.scheduler_app is not None and scheduler_app_dict is not None:
            self.scheduler_app.load_state_dict(scheduler_app_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float, cam_infos : Optional[list] = None):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        colors = torch.tensor(np.asarray(pcd.colors)).float().cuda()
        
        N_cams = len(cam_infos)

        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud), 0.0000001)
        dist = torch.sqrt(dist2)
        dist_filter = dist < self.spatial_lr_scale * 1.0 # Rule out super far points.
        fused_point_cloud = fused_point_cloud[dist_filter]
        colors = colors[dist_filter]
        dist = dist[dist_filter]

        N_init = colors.shape[0]
        logger.info("Number of points at initialisation : %s", N_init)

        scales = torch.log(torch.clamp_max(dist, self.spatial_lr_scale * 1.0))[..., None].repeat(1, 3)
        rots = torch.zeros((N_init, 4), device = self.device)
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((N_init, 1), dtype=torch.float, device = self.device))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._dummy_variable = nn.Parameter(torch.zeros((N_init, 1), device=self.device).requires_grad_(True))

        c_base_vals = inverse_sigmoid(torch.clamp(colors, 1e-6, 1.0 - 1e-6)) # inv_sigmoid(Base colors) per Gaussian primitives
        self.c_base = nn.Parameter(c_base_vals.requires_grad_(True))
        
        self.sh_coeffs = None
        if self.use_sh_coeffs:
            self.sh_coeffs = nn.Parameter(torch.zeros((N_init, self.dim_sh_coeffs), device = self.device).requires_grad_(True))

        self.max_radii2D = torch.zeros(self.get_xyz.shape[0], device = self.device)
        self.max_influence_accum = torch.zeros(self.get_xyz.shape[0], device = self.device)
        if cam_infos:
            self.l_app_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
            self.l_apps = nn.Parameter(torch.zeros((N_cams, self.dim_l_app), device = self.device).requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1)).cuda()
        self.denom = torch.zeros((self.get_xyz.shape[0], 1)).cuda()
        self.max_influence_accum = torch.zeros(self.get_xyz.shape[0], device=self.device)

        gaussian_params = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self.c_base], 'lr': training_args.c_base_lr, "name": "c_base"},
        ]
        if self.use_sh_coeffs:
            gaussian_params.append({'params': [self.sh_coeffs], 'lr': training_args.sh_coeffs_lr, "name": "sh_coeffs"})

        self.optimizer = SparseGaussianAdam(gaussian_params, lr=0.0, eps=1e-15)
        self.using_sparse_adam = True
        
        # Network optimizer for act_decoder (without l_apps)
        net_params = []
        for param in self.act_decoder.parameters():
            net_params.append({'params': [param], 'lr': training_args.act_decode_lr, "name": "act_decoder"})
        self.optimizer_net = torch.optim.Adam(net_params, lr=0.0, eps=1e-15)
        self.scheduler_net = torch.optim.lr_scheduler.ChainedScheduler(
            [
                torch.optim.lr_scheduler.LinearLR(self.optimizer_net, start_factor=0.05, total_iters=100),
                torch.optim.lr_scheduler.MultiStepLR(self.optimizer_net, milestones=training_args.act_decode_lr_steps, gamma=0.33)
            ]
        )
        
        # Separate optimizer for appearance embeddings (l_apps)
        if len(self.l_apps) > 0:
            app_params = [{'params': [self.l_apps], 'lr': training_args.app_lr_init, "name": "l_apps"}]
            self.optimizer_app = torch.optim.Adam(app_params, lr=0.0, eps=1e-15)
            self.scheduler_app = torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer_app, 
                gamma=1.0  # Will be updated by l_apps_scheduler_args
            )
        else:
            self.optimizer_app = None
            self.scheduler_app = None
        
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self.l_apps_scheduler_args = get_expon_lr_func(lr_init=training_args.app_lr_init,
                                                        lr_final=training_args.app_lr_final,
                                                        lr_delay_steps=training_args.app_lr_delay_steps,
                                                        lr_delay_mult=training_args.app_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def deactivate_gradient(self, exceptance : list[str] = []):
        self._xyz.requires_grad_('xyz' in exceptance)
        self._scaling.requires_grad_('scaling' in exceptance)
        self._rotation.requires_grad_('rotation' in exceptance)
        self._opacity.requires_grad_('opacity' in exceptance)
        self.c_base.requires_grad_('c_base' in exceptance)
        if len(self.l_apps) > 0:
            self.l_apps.requires_grad_('l_apps' in exceptance)
        if self.use_sh_coeffs:
            self.sh_coeffs.requires_grad_('sh_coeffs' in exceptance)
        for param in self.act_decoder.parameters():
            param.requires_grad_('color_decoder' in exceptance)

    def activate_gradient(self, exceptance : list[str] = []):
        self._xyz.requires_grad_('xyz' not in exceptance)
        self._scaling.requires_grad_('scaling' not in exceptance)
        self._rotation.requires_grad_('rotation' not in exceptance)
        self._opacity.requires_grad_('opacity' not in exceptance)
        self.c_base.requires_grad_('c_base' not in exceptance)
        if len(self.l_apps) > 0:
            self.l_apps.requires_grad_('l_apps' not in exceptance)
        if self.use_sh_coeffs:
            self.sh_coeffs.requires_grad_('sh_coeffs' not in exceptance)
        for param in self.act_decoder.parameters():
            param.requires_grad_('color_decoder' not in exceptance)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
        if self.optimizer_app is not None:
            for param_group in self.optimizer_app.param_groups:
                if param_group["name"] == "l_apps":
                    lr = self.l_apps_scheduler_args(iteration)
                    param_group['lr'] = lr
        # Return xyz lr for compatibility
        return self.xyz_scheduler_args(iteration)
            
    def step_optimizers(self, set_to_none= True, visibility_filter = None):
        if self.using_sparse_adam:
            self.optimizer.step(visibility_filter, self.N)
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=set_to_none)
        self.optimizer_net.step()
        self.optimizer_net.zero_grad(set_to_none=set_to_none)
        self.scheduler_net.step()
        if self.optimizer_app is not None:
            self.optimizer_app.step()
            self.optimizer_app.zero_grad(set_to_none=set_to_none)
        if self.scheduler_app is not None:
            self.scheduler_app.step()

    def save_checkpoint(self, iteration, path):
        """
        Saves the model checkpoint to the specified path.
        :param iteration: current iteration number
        :param path: path to save the model
        :return: True if successful, False otherwise
        """
        save_dict = {
            "model_params" : self.capture(),
            "iteration" : iteration,
        }
        try:
            torch.save(save_dict, path)
        except Exception as e:
            logger.error(f"Error saving checkpoint to {path}: {e}")
            return False
        logger.info(f"GaussianModel saved at {path}")
        return True

    
    def load_checkpoint(self, path, opt_args, eval : bool = False):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.restore(loaded_dict["model_params"], opt_args)
        if eval:
            self.deactivate_gradient()

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self.c_base = optimizable_tensors["c_base"]
        if self.use_sh_coeffs:
            self.sh_coeffs = optimizable_tensors["sh_coeffs"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._dummy_variable = nn.Parameter(self._dummy_variable[valid_points_mask].detach().requires_grad_(True))

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.max_influence_accum = self.max_influence_accum[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        # Add newly generated tensors to optimizer params
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                                                    dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                                                       dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_c_base, new_sh_coeffs, new_opacities, new_scaling,
                              new_rotation, new_dummy_variable):
        d = {"xyz": new_xyz,
             "c_base": new_c_base,
             "opacity": new_opacities,
             "scaling": new_scaling,
             "rotation": new_rotation}
        if self.use_sh_coeffs and new_sh_coeffs is not None:
            d["sh_coeffs"] = new_sh_coeffs

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self.c_base = optimizable_tensors["c_base"]
        if self.use_sh_coeffs and "sh_coeffs" in optimizable_tensors:
            self.sh_coeffs = optimizable_tensors["sh_coeffs"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._dummy_variable = nn.Parameter(
            torch.cat((self._dummy_variable, new_dummy_variable), dim=0).detach().requires_grad_(True)
        )

        # reset gradient stats (these are per-interval)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device = self.device)
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device = self.device)
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device = self.device)
        # Extend max_influence_accum for new Gaussians (preserve old values, they persist across densification cycles)
        N_new = new_xyz.shape[0]
        self.max_influence_accum = torch.cat([self.max_influence_accum, torch.zeros(N_new, device=self.device)])

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.N
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros(n_init_points, device = self.device)
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device = self.device)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_c_base = self.c_base[selected_pts_mask].repeat(N, 1)
        new_sh_coeffs = None
        if self.use_sh_coeffs:
            new_sh_coeffs = self.sh_coeffs[selected_pts_mask].repeat(N, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)
        new_dummy_variable = self._dummy_variable[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(new_xyz, new_c_base, new_sh_coeffs, new_opacity, new_scaling, new_rotation, new_dummy_variable)
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), dtype=bool, device = self.device)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)

        new_xyz = self._xyz[selected_pts_mask]
        new_c_base = self.c_base[selected_pts_mask]
        new_sh_coeffs = None
        if self.use_sh_coeffs:
            new_sh_coeffs = self.sh_coeffs[selected_pts_mask]
        os_original = self.opacity_activation(self._opacity[selected_pts_mask])
        os_new = 1.0 - torch.sqrt(os_original)
        new_opacities = self.inverse_opacity_activation(os_new)
        
        with torch.no_grad():
            self._opacity[selected_pts_mask] = new_opacities

        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_dummy_variable = self._dummy_variable[selected_pts_mask]
        self.densification_postfix(new_xyz, new_c_base, new_sh_coeffs, new_opacities, new_scaling, new_rotation, new_dummy_variable)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter, camera : Camera):
        if camera.has_mask():
            mask = camera.mask.to(self.device)
            all_mask = torch.all(mask, dim=0) if len(mask.shape) >= 3 else mask
            uvs, zs = project_points(self.get_xyz[update_filter], camera)
            
            # Use F.grid_sample to sample mask values at uvs
            H, W = camera.image_height, camera.image_width
            
            # Convert mask to float and add batch/channel dimensions: (1, 1, H, W)
            mask_tensor = all_mask.float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            
            # Convert pixel coordinates (u, v) to normalized coordinates [-1, 1]
            # uvs shape: (M, 2) where M is the number of True values in update_filter
            # uvs[:, 0] is u (x/column) and uvs[:, 1] is v (y/row)
            u_norm = (uvs[:, 0] / (W - 1)) * 2.0 - 1.0  # Normalize u to [-1, 1]
            v_norm = (uvs[:, 1] / (H - 1)) * 2.0 - 1.0  # Normalize v to [-1, 1]
            
            # Reshape to (1, M, 1, 2) for grid_sample
            # grid_sample expects (x, y) where x is column (u) and y is row (v)
            grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(2)  # (1, M, 1, 2)
            
            # Sample mask values using grid_sample
            # mode='nearest' for boolean masks, padding_mode='zeros' for out-of-bounds
            sampled_mask = F.grid_sample(mask_tensor, grid, mode='nearest', padding_mode='zeros', align_corners=True)
            sampled_mask = sampled_mask.squeeze().bool()  # (M,) boolean
            
            # Update filter: only keep points that are both in update_filter AND within valid mask regions
            # Create a new filter that maps sampled_mask back to original indices
            new_filter = torch.zeros_like(update_filter, dtype=torch.bool)
            new_filter[update_filter] = sampled_mask
            update_filter = new_filter
        
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def update_max_influence(self, max_influence: torch.Tensor):
        """Update the running max of per-Gaussian influence values.
        Called after each render during the densification period.
        Args:
            max_influence: (N,) tensor of per-Gaussian max influence from the rasterizer.
        """
        self.max_influence_accum = torch.max(self.max_influence_accum, max_influence)

    def reset_max_influence(self):
        """Reset the accumulated max influence buffer (e.g. after influence-based pruning)."""
        self.max_influence_accum = torch.zeros(self.N, device=self.device)

    def prune_by_max_influence(self, influence_thr: float) -> int:
        """Prune Gaussians whose accumulated max influence is below the threshold.
        Args:
            influence_thr: Gaussians with max_influence_accum < influence_thr are pruned.
        Returns:
            Number of pruned Gaussians.
        """
        low_influence_mask = self.max_influence_accum < influence_thr
        n_pruned = low_influence_mask.sum().item()
        if n_pruned > 0:
            self.prune_points(low_influence_mask)
        return n_pruned