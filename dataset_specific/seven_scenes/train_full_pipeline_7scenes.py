import gc
import sys

import torch
from scene.scene import Scene

from dataset_specific.seven_scenes.datareader_7scenes import Datareader7Scenes
from argparse import ArgumentParser
from gs_utils.general_utils import safe_state, get_iterations

from arguments import get_args_from_json
from dataset_specific.seven_scenes.scene_names import scene_names
from fgs_loc_utils.fm_model_utils import load_dinov2_model

from training.train_gaussians import train_gaussians
from training.train_2d3d_matching import train_2d3d_matching
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = ArgumentParser(description="Full pipeline: Gaussian training → 2D-3D matcher training for 7-Scenes")

    # ── Param groups (same as train_gaussians_7scenes.py) ─────────────────

    # ── Shared CLI args ───────────────────────────────────────────────────
    parser.add_argument('--device_id',       type=int,   default=0)
    parser.add_argument('--debug_from',      type=int,   default=-1)
    parser.add_argument('--config_path',     type=str,   default=None)
    parser.add_argument('--load_iteration',  type=int,   default=None,
                        help="GS checkpoint to resume from (None = start fresh, -1 = latest for matcher stage)")
    parser.add_argument('--scene_names',     type=str,   nargs='+', default=[])
    parser.add_argument('--test_rate',       type=float, default=0.1)
    parser.add_argument('--checkpoint_rate', type=float, default=0.5)
    parser.add_argument('--quiet',           action="store_true")
    parser.add_argument('--detect_anomaly',  action="store_true", default=False)
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("train_full_pipeline_7scenes", args.log_dir)

    if not args.scene_names:
        args.scene_names = scene_names

    # ── Device ────────────────────────────────────────────────────────────
    try:
        torch.cuda.set_device(args.device_id)
        logger.info("Set device to %s", torch.cuda.current_device())
    except RuntimeError:
        logger.warning(f"Not valid cuda device ID {args.device_id}. Defaulting to 0.")
        torch.cuda.set_device(0)
    device = torch.device('cuda')

    # ── Config ────────────────────────────────────────────────────────────
    assert args.config_path is not None, "Please provide --config_path"
    params = get_args_from_json(parser, args.config_path)

    model_params       = params.model_params
    pipeline_params    = params.pipeline_params
    dataset_params     = params.dataset_params
    opt_params         = params.optimization_params
    encdec_params      = params.enc_dec_params
    matcher_opt_params = params.matcher_opt_params
    loc_params         = params.localization_params

    # ── Shared iteration schedules ────────────────────────────────────────
    gs_max_iter      = opt_params.iterations
    gs_test_iters    = get_iterations(gs_max_iter, args.test_rate)
    gs_ckpt_iters    = get_iterations(gs_max_iter, args.checkpoint_rate)

    net_max_iter     = matcher_opt_params.matcher_opt_iterations
    net_test_iters   = get_iterations(net_max_iter, args.test_rate)
    net_ckpt_iters   = get_iterations(net_max_iter, args.checkpoint_rate)

    # ── DINOv2 (loaded once, shared across all scenes) ────────────────────
    dino_model, patch_size = load_dinov2_model(encdec_params, device)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # ── Main loop ─────────────────────────────────────────────────────────
    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        logger.info(f"[Stage 1] Training Gaussians  —  Scene: {scene_name}")

        dataset_params.scene_name      = scene_name
        dataset_params.seq_no          = -1
        dataset_params.full_scene_name = ''
        dataset_params.max_test_cam = 100

        dataset_reader = Datareader7Scenes(dataset_params)

        # ── Stage 1: Gaussian training ────────────────────────────────────
        gs_load_iter = args.load_iteration
        if gs_load_iter == 0:
            gs_load_iter = None

        model_params.eval = False
        scene = Scene(model_params, dataset_reader, opt_params, device=device, load_iteration=gs_load_iter, remove_existing=True)
        train_gaussians(scene, pipeline_params, gs_test_iters, gs_ckpt_iters, debug_from=args.debug_from)
        del scene
        torch.cuda.empty_cache()
        gc.collect()
        logger.info(f"[Stage 1] Scene {scene_name} — Gaussian training done.")

        # ── Stage 2: 2D-3D matcher training ──────────────────────────────
        logger.info(f"[Stage 2] Training 2D-3D Matcher  —  Scene: {scene_name}")

        model_params.eval = True          # Gaussians are frozen for matcher training
        dataset_reader.dataset_params.max_test_cam = -1
        scene = Scene(model_params, dataset_reader, opt_params, device=device, load_iteration=-1)   # load the GS checkpoint just saved

        model_params, _, _ = scene.get_params()
        scene.setup_networks(model_params.localizer_name, encdec_params,
                             matcher_opt_params, dino_model,
                             None, load_existing_conf = False)
        train_2d3d_matching(scene, pipeline_params, encdec_params,
                            matcher_opt_params, loc_params,
                            net_test_iters, net_ckpt_iters,
                            dino_model=dino_model,
                            network_iteration=None)

        del scene
        torch.cuda.empty_cache()
        gc.collect()
        logger.info(f"[Stage 2] Scene {scene_name} — Matcher training done.")

    add_summary("Full pipeline training complete for all scenes.")
