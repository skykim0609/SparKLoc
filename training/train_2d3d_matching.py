import torch, os

import random
from gs_utils.loss_utils import Ema
from scene.scene import Scene

from typing import Optional
from tqdm.auto import tqdm

from training.loss_calculators import MatcherLossCalculator
from fgs_loc_utils.fm_model_utils import make_transform
from torchvision.transforms import Compose as TT

from keygaussian_matching.kg_extraction import KeyGaussianExtraction, extract_key_gaussians


from arguments import PipelineParams, EncDecParams, LocalizationParams, MatcherOptParams
import logging

from gs_utils.logging_utils import add_summary

logger = logging.getLogger(__name__)

def training_report(iteration, ind_values : dict, loss_calc : MatcherLossCalculator, scene: Scene, input_transform : TT,
                    final : bool = False):
    torch.cuda.empty_cache()
    all_test_cams = scene.getTestCameras()
    all_train_cams = scene.getTrainCameras()
    validation_configs = ({'name': 'test', 'cameras': [all_test_cams[idx % len(all_test_cams)] for idx in range(0, len(all_test_cams), 10)]},
                          {'name': 'train','cameras': [all_train_cams[idx % len(scene.getTrainCameras())] for idx in range(0, len(all_train_cams), 10)]})
    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            key_loss_pairs = {"PSNR": 0.0}
            for key in ind_values.keys():
                key_loss_pairs[key] = 0.0
            for idx, viewpoint in enumerate(config['cameras']):
                render_pkg_eva, total_loss_eval, ind_values_eval = loss_calc.compute_matcher_loss_functions(iteration, viewpoint, input_transform)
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

def train_2d3d_matching(scene : Scene, pipeline_params : PipelineParams, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams,
                         loc_params : LocalizationParams, test_iterations : list[int], checkpoint_iterations : list[int] = [],
                         dino_model : Optional[torch.nn.Module] = None, network_iteration : Optional[int] = None):

    coarse_2d_opt = scene.coarse_2d_optimizer
    sparse_3d_opt = scene.sparse_3d_optimizer
    sparse_3d_field = scene.sparse_3d_optimizer.network
    attn_matcher_opt = scene.attn_matcher_optimizer

    if sparse_3d_field.key_gs_idxs.numel() == 0:
        model_params = scene.get_params()[0]
        net_dir = scene.get_network_save_dir(model_params.localizer_name, network_iter = None)
        save_path = os.path.join(net_dir, "sparse_field_metadata.pth")
        if os.path.exists(save_path):
            logger.info("Loading sparse field data from %s", save_path)
            sparse_metadata = torch.load(save_path, weights_only = True, map_location = scene.device)
            key_gs_idxs = sparse_metadata['key_gs_idxs']
            med_depth = sparse_metadata['med_depth']
        else:
            bg = torch.ones(3) if model_params.white_background else torch.zeros(3)
            kg_extractor = KeyGaussianExtraction(loc_params, pipeline_params, scene.gaussians, bg.to(scene.device))
            with torch.no_grad():
                train_cams = scene.getTrainCameras()
                sample_train_cams = random.sample(train_cams, min(400, len(train_cams)))
                kg_extractor.evaluate_med_depth(sample_train_cams, downsample_by = 8.0)
                key_gs_idxs = extract_key_gaussians(kg_extractor, train_cams, max_cams = -1)
                med_depth = torch.tensor(kg_extractor.med_depth, device=scene.device).float()
            torch.save({
                'key_gs_idxs': key_gs_idxs,
                'med_depth': med_depth
                }, save_path)
            logger.info(f"Saved Sparse Field data to {save_path}")
        sparse_3d_opt.setup_sparse_features(key_gs_idxs, med_depth)
        logger.info("Setup Key Gs : %s", key_gs_idxs.shape[0])
    loss_calc = MatcherLossCalculator(scene, pipeline_params, encdec_params, matcher_opt_params, loc_params)

    max_iterations = matcher_opt_params.matcher_opt_iterations
    first_iter = attn_matcher_opt.iteration # starts from 0 if not loaded

    gaussians = scene.gaussians
    gaussians.deactivate_gradient() # No more optimizations for gaussian components

    model_params, _, dataset_params = scene.get_params()
    localizer_name = model_params.localizer_name
    scene_name = dataset_params.scene_name

    # Build input transform from a representative camera size
    all_train_cams = scene.getTrainCameras()
    rep_cam = all_train_cams[0]
    upsample = encdec_params.upsample_input_by
    H_in = rep_cam.image_height * upsample
    W_in = rep_cam.image_width * upsample
    input_transform = make_transform(H_in, W_in, patch_size =  dino_model.patch_size)

    ema_total = Ema()
    emas = {}
    report_progress_every = 10

    progress_bar = tqdm(range(first_iter, max_iterations), desc=f"Matcher Training {scene_name}", position=0)
    first_iter += 1

    viewpoint_stack = None
    coarse_2d_opt.activate_gradient()
    sparse_3d_opt.activate_gradient()
    attn_matcher_opt.activate_gradient()

    for iteration in range(first_iter, max_iterations + 1):
        # Set networks to training mode
        coarse_2d_opt.network.train()
        sparse_3d_opt.network.train()
        attn_matcher_opt.network.train()

        # Select random camera
        if not viewpoint_stack:
            viewpoint_stack = all_train_cams.copy()
        viewpoint_cam = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))

        # Compute matcher loss (Gaussian parameters are frozen; no grad flows through them)
        render_pkg, total_loss, individual_losses = loss_calc.compute_matcher_loss_functions(iteration, viewpoint_cam, input_transform)
        if total_loss is None:
            continue
        
        # Backward pass
        total_loss_val = total_loss.item()
        total_loss.backward()

        with torch.no_grad():
            # Track losses for logging
            losses_for_log = {}
            losses_for_log["Loss"] = ema_total.addVal(total_loss_val)
            for key in individual_losses.keys():
                if key not in emas:
                    emas[key] = Ema()
                losses_for_log[key] = emas[key].addVal(individual_losses[key])

            # Step all network optimizers
            coarse_2d_opt.step()
            sparse_3d_opt.step()
            attn_matcher_opt.step()

            # Update progress bar
            if iteration % report_progress_every == 0:
                postfix = {key: f"{val:.5f}" for key, val in losses_for_log.items()}
                progress_bar.set_postfix(postfix)
                progress_bar.update(report_progress_every)

            if iteration == max_iterations:
                progress_bar.close()

        # Training report at testing iterations (eval mode, no grad)
        if iteration in test_iterations:
            coarse_2d_opt.network.eval()
            sparse_3d_opt.network.eval()
            attn_matcher_opt.network.eval()
            with torch.no_grad():
                training_report(iteration, individual_losses, loss_calc, scene, input_transform,
                                final=(iteration == max_iterations))

        # Save checkpoint at checkpoint iterations
        if iteration in checkpoint_iterations:
            logger.info(f"[ITER {iteration}] Saving Matcher Checkpoint")
            scene.save_networks(localizer_name, iteration)
            logger.info(f"Saved matcher checkpoint at iteration {iteration}.")

        torch.cuda.empty_cache()
