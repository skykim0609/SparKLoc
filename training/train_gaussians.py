import os
import torch

from random import randint
from gs_utils.loss_utils import Ema
from scene.scene import Scene

from tqdm.auto import tqdm
from gs_utils.image_utils import psnr
import random

from training.loss_calculators import LossCalculator

from arguments import PipelineParams
import logging

from gs_utils.logging_utils import add_summary

logger = logging.getLogger(__name__)

max_gaussians = 1200000
max_train_cams = 6000

def training_report(iteration, ind_values : dict, loss_calc : LossCalculator, scene: Scene, final : bool = False):
    torch.cuda.empty_cache()
    all_test_cams = scene.getTestCameras()
    all_train_cams = scene.getTrainCameras()
    validation_configs = ({'name': 'test', 'cameras': [all_test_cams[idx % len(all_test_cams)] for idx in range(0, len(all_test_cams), 10)]},
                          {'name': 'train','cameras': [all_train_cams[idx % len(scene.getTrainCameras())] for idx in range(0, len(all_train_cams), 10)]})
    device = loss_calc.bg.device
    l_dropout_original = loss_calc.dropout_l_app
    loss_calc.dropout_l_app = 0.0
    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            key_loss_pairs = {"PSNR": 0.0}
            for key in ind_values.keys():
                key_loss_pairs[key] = 0.0
            for idx, viewpoint in enumerate(config['cameras']):
                use_l_app = False if config['name'] == 'test' else True
                render_pkg_eva, total_loss_eval, ind_values_eval = loss_calc.compute_loss_functions(iteration, viewpoint, use_l_app)
                image = torch.clamp(render_pkg_eva['render'].detach().to(device), 0.0, 1.0)
                gt_image_target = viewpoint.original_image.clone().to(device)
                if loss_calc.use_mask:
                    mask = viewpoint.mask
                    sky_mask = torch.logical_not(mask[1]).to(device)
                    gt_image_target[:, sky_mask] = loss_calc.bg.unsqueeze(-1)
                ind_values_eval['PSNR'] = psnr(image, gt_image_target).mean().item()
                for key, val in key_loss_pairs.items():
                    if key in ind_values_eval:
                        key_loss_pairs[key] = val + ind_values_eval[key]
            for key, val in key_loss_pairs.items():
                key_loss_pairs[key] = val / len(config['cameras'])
            print_line = f"[ITER{iteration}] - {config['name']} "
            for key, val in key_loss_pairs.items():
                if key in ind_values_eval: print_line += f"{key} {val:.5f}, "
            if final:
                scene_label = os.path.basename(os.path.dirname(scene.model_path))
                add_summary(f"[{scene_label}] {print_line.rstrip(', ')}")
            else:
                logger.info(print_line.rstrip(", "))
        torch.cuda.empty_cache()
    loss_calc.dropout_l_app = l_dropout_original

def train_gaussians(scene : Scene, pipe : PipelineParams, testing_iterations : list[int], checkpoint_iterations : list[int], debug_from : int = -1):
    model_params, opt, dataset_params = scene.get_params()
    model_params.eval = False  # Gaussians stay trainable
    first_iter = scene.loaded_iter
    if first_iter is None: first_iter = 0
    gaussians = scene.gaussians
    max_iteration = opt.iterations

    gaussians.training_setup(opt)

    loss_calc = LossCalculator(scene, pipe)

    viewpoint_stack = None
    ema_total = Ema()
    emas = {}

    scene_name = dataset_params.scene_name

    progress_bar = tqdm(range(first_iter, max_iteration), desc=f"GS Training {scene_name}", position=0)
    first_iter += 1
    
    all_train_cams = scene.getTrainCameras() + scene.getTestCameras()
    if len(all_train_cams) > max_train_cams:
        all_train_cams = sorted(all_train_cams, key=lambda x: x.image_name)
        step = len(all_train_cams) / max_train_cams
        all_train_cams = [all_train_cams[int(i * step)] for i in range(max_train_cams)]
    random.shuffle(all_train_cams)

    report_progress_every = 10

    # Epoch tracking for influence-based pruning
    epoch_complete_since_last_influence_prune = False
    
    for iteration in range(first_iter, max_iteration + 1):
        
        # Update learning rate
        gaussians.update_learning_rate(iteration)
        
        # Select random camera; detect epoch completion when viewpoint_stack empties
        if not viewpoint_stack:
            if viewpoint_stack is not None:
                # viewpoint_stack was an empty list (not initial None) -> a full epoch just completed
                epoch_complete_since_last_influence_prune = True
            viewpoint_stack = all_train_cams.copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        
        if (iteration - 1) == debug_from:
            pipe.debug = True
        
        # Compute loss
        render_pkg, total_loss, individual_losses = loss_calc.compute_loss_functions(iteration, viewpoint_cam)
        viewspace_point_tensor, visibility_filter, radii = render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Backward pass
        total_loss.backward()
        
        with torch.no_grad():
            # Track losses for logging
            losses_for_log = {}
            losses_for_log["Loss"] = ema_total.addVal(total_loss.item())
            for key, val in individual_losses.items():
                if key not in emas.keys():
                    emas[key] = Ema()
                losses_for_log[key] = emas[key].addVal(individual_losses[key])
            
            # Update progress bar
            if iteration % report_progress_every == 0:
                postfix = {}
                for key, loss_for_log in losses_for_log.items():
                    postfix[key] = f"{loss_for_log:.5f}"
                postfix["# points"] = f"{gaussians.N}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(report_progress_every)
            
            if iteration == max_iteration:
                progress_bar.close()
            
            # Training report at testing iterations
            if iteration in testing_iterations:
                training_report(iteration, individual_losses, loss_calc, scene, final=(iteration == max_iteration))
            
            ####################################### Densification
            if iteration < opt.densify_until_iter and gaussians.N < max_gaussians:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter]
                )
                # Track per-Gaussian max influence for influence-based pruning
                gaussians.update_max_influence(render_pkg["max_influence"])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, viewpoint_cam)
                
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 1:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)

                    # Influence-based pruning: only apply if a full epoch has passed
                    # since the last influence prune to avoid penalizing Gaussians visible
                    # from only a subset of viewpoints that weren't sampled in a short interval
                    if epoch_complete_since_last_influence_prune and opt.influence_cull > 0:
                        gaussians.prune_by_max_influence(opt.influence_cull)
                        gaussians.reset_max_influence()
                        epoch_complete_since_last_influence_prune = False

                    if iteration % opt.opacity_reset_interval == 0 or (model_params.white_background and iteration == opt.densify_from_iter):
                        if iteration < opt.opacity_reset_until:
                            gaussians.reset_opacity()
            ############################################
            
            # Optimizer step
            gaussians.step_optimizers(True, visibility_filter)
            
            # Save checkpoint
            if iteration in checkpoint_iterations:
                logger.info(f"[ITER {iteration}] Saving checkpoint")
                scene.save(iteration)
                logger.info(f"Saved checkpoint at iteration {iteration}.")
        
        torch.cuda.empty_cache()
    