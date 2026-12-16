import torch
import torch.nn.functional as F
import random

from scene import Scene
from arguments import PipelineParams
from scene.cameras import Camera
from gs_utils.loss_utils import l1_loss, ssim, masked_l1_loss, masked_ssim
from gaussian_renderer import render_gaussians, render_args_l_app_post, render_args_no_l_post
from training.loss_calculators.matcher_train_utils import apply_transform

class LossCalculator:
    def __init__(self, scene : Scene, pipeline_params : PipelineParams, dropout_l_app : float = 0.1):
        model_params, opt_params, dataset_params = scene.get_params()
        self.opt = opt_params
        self.gaussians = scene.gaussians
        bg = torch.ones(3) if model_params.white_background else torch.zeros(3)
        self.bg = bg.to(scene.device)
        self.render_args_l0 = [pipeline_params, self.bg, *render_args_no_l_post]
        self.render_args_l_app = [pipeline_params, self.bg, *render_args_l_app_post]
        self.use_mask = dataset_params.use_mask
        self.dropout_l_app = dropout_l_app
        self.augmentation = None
        self.scale_thr = 0.1 * float(scene.cameras_extent)

    @staticmethod
    def add_loss_func(total_loss: torch.Tensor, ind_values: dict[str, float], loss: torch.Tensor, weight: float, key: str):
        loss_ = 1.0 - loss if "ssim" in key.lower() else loss
        total_loss = total_loss + weight * loss_
        ind_values[key] = loss.item()
        return total_loss, ind_values

    def prepare_values(self, cam: Camera, use_l_app: bool = True):
        render_args = self.render_args_l_app if use_l_app else self.render_args_l0
        render_pkg = render_gaussians(cam, self.gaussians, *render_args)
        gt_image = cam.original_image.to(self.gaussians.device)
        if self.augmentation is not None:
            gt_image = apply_transform(gt_image, self.augmentation)
        sky_mask = None
        valid_mask = None
        if self.use_mask:
            mask = cam.mask
            if mask.shape[0] == 3: # Outdoor
                sky_mask = torch.logical_not(mask[1])
                valid_mask = torch.logical_and(mask[0], mask[2]) # Don't exclude Sky
            else: # Indoor
                valid_mask = mask
        if sky_mask is not None:
            gt_image = gt_image.clone()
            gt_image[:, sky_mask] = self.bg.unsqueeze(-1)
        return gt_image, sky_mask, valid_mask, render_pkg

    def compute_loss_functions(self, iteration: int, cam: Camera, use_l_app: bool = True):
        dropout_l_app = self.dropout_l_app
        if random.random() < dropout_l_app:
            use_l_app = False
        gt_image, sky_mask, valid_mask, render_pkg = self.prepare_values(cam, use_l_app)
        image = render_pkg["render"]
        ind_values = {}
        total_loss = 0.0
        # Image loss
        if not self.use_mask:
            Ll1 = l1_loss(image, gt_image)
            ssim_val = ssim(image, gt_image)
        else:
            Ll1 = masked_l1_loss(image, gt_image, valid_mask)
            ssim_val = masked_ssim(image, gt_image, valid_mask)
        total_loss, ind_values = self.add_loss_func(total_loss, ind_values, Ll1, 1.0 - self.opt.lambda_dssim, "l1")
        total_loss, ind_values = self.add_loss_func(total_loss, ind_values, ssim_val, self.opt.lambda_dssim, "ssim")
        ind_values["image_loss"] = total_loss.item()
        
        # Scaling loss
        if iteration > self.opt.densify_from_iter + 500:
            max_scales = self.gaussians.get_scaling.max(dim=1).values
            max_scale_loss = F.relu(max_scales - self.scale_thr).mean()
            total_loss, ind_values = self.add_loss_func(total_loss, ind_values, max_scale_loss, 0.01, "max_scale")

        # For outdoor : sky mask loss
        if sky_mask is not None and iteration >= self.opt.densify_from_iter + 500:
            if sky_mask.sum() == 0:
                sky_loss = torch.tensor(0.0, device=self.gaussians.device)
            else:
                alpha = render_pkg['alpha'].squeeze()
                sky_loss = alpha[sky_mask].mean()
            total_loss, ind_values = self.add_loss_func(total_loss, ind_values, sky_loss, 0.1, "sky")# We also add alpha loss because sky is set to bg
        return render_pkg, total_loss, ind_values