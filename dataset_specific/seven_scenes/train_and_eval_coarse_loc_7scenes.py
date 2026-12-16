import gc
import os, sys

import torch
from scene.scene import Scene

from gaussian_renderer import render_args_no_l_post
from dataset_specific.seven_scenes.datareader_7scenes import Datareader7Scenes
from argparse import ArgumentParser
from gs_utils.general_utils import safe_state, get_iterations

from arguments import get_args_from_json
from dataset_specific.seven_scenes.scene_names import scene_names
from fgs_loc_utils.fm_model_utils import load_dinov2_model

from training.train_2d3d_matching import train_2d3d_matching
from localization.evaluation.coarse_loc_evaluation import evaluate_coarse_loc_2d3d
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = ArgumentParser(
        description="Train 2D-3D Matching then Evaluate Coarse Localization for 7-Scenes"
    )

    # ── Shared args ───────────────────────────────────────────────────────────
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=-1)
    parser.add_argument("--scene_names", type=str, nargs='+', default=[])
    parser.add_argument("--quiet", action="store_true")

    # ── Training-specific args ────────────────────────────────────────────────
    parser.add_argument("--network_iteration", type=int, default=None)
    parser.add_argument("--test_rate", type=float, default=0.25)
    parser.add_argument("--checkpoint_rate", type=float, default=0.5)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--load_field_data_from", type=str, default=None)

    # ── Evaluation-specific args ──────────────────────────────────────────────
    parser.add_argument("--output_root", type=str, default="outputs/coarse_loc_2d3d")
    parser.add_argument("--visualize_every", type=int, default=10)
    # Which saved checkpoint to load for evaluation; -1 loads the latest.
    parser.add_argument("--eval_network_iteration", type=int, default=-1)
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("train_and_eval_coarse_loc_7scenes", args.log_dir)

    if not args.scene_names:
        args.scene_names = scene_names

    try:
        torch.cuda.set_device(args.device_id)
        logger.info("Set device to %s", torch.cuda.current_device())
    except RuntimeError:
        logger.warning(f"Not valid cuda device ID {args.device_id}. Defaulting to 0.")
        torch.cuda.set_device(0)
    device = torch.device('cuda')

    # ── Parse config ──────────────────────────────────────────────────────────
    config_path = args.config_path
    assert config_path is not None, "Please provide --config_path"
    params = get_args_from_json(parser, config_path)

    model_params = params.model_params
    pipeline_params = params.pipeline_params
    dataset_params = params.dataset_params
    opt_params = params.optimization_params
    encdec_params = params.enc_dec_params
    matcher_opt_params = params.matcher_opt_params
    loc_params = params.localization_params

    model_params.eval = True

    dino_model, patch_size = load_dinov2_model(encdec_params, device)

    max_iter = matcher_opt_params.matcher_opt_iterations
    test_iterations = get_iterations(max_iter, args.test_rate)
    checkpoint_iterations = get_iterations(max_iter, args.checkpoint_rate)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # ── Loop over scenes ──────────────────────────────────────────────────────
    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        logger.info(f"Scene: {scene_name}")

        dataset_params.scene_name = scene_name
        dataset_params.seq_no = -1
        dataset_params.full_scene_name = ''

        # ── Step 1: Training ──────────────────────────────────────────────────
        logger.info(f"[{scene_name}] Step 1: Training 2D-3D Matching")

        dataset_reader = Datareader7Scenes(dataset_params)

        # heads is a small scene; warm-start from an intermediate checkpoint
        network_iteration = args.network_iteration

        scene = Scene(model_params, dataset_reader, opt_params, device=device,
                        load_iteration=args.load_iteration)
        model_params, _, _ = scene.get_params()
        load_existing_conf = network_iteration is not None and network_iteration != 0
        scene.setup_networks(model_params.localizer_name, encdec_params, matcher_opt_params,
                             dino_model, network_iteration, load_existing_conf,
                             load_field_data_from=args.load_field_data_from)
        train_2d3d_matching(scene, pipeline_params, encdec_params, matcher_opt_params,
                            loc_params, test_iterations, checkpoint_iterations,
                            dino_model=dino_model, network_iteration=network_iteration)

        del scene
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(f"[{scene_name}] Training done.")

        # ── Step 2: Evaluation ────────────────────────────────────────────────
        logger.info(f"[{scene_name}] Step 2: Evaluating Coarse Localization")

        dataset_params.max_test_cam = -1
        dataset_reader = Datareader7Scenes(dataset_params)

        scene = Scene(model_params, dataset_reader, opt_params, device=device,
                        load_iteration=args.load_iteration, load_only='test')
        model_params, _, _ = scene.get_params()
        scene.setup_networks(model_params.localizer_name, encdec_params, matcher_opt_params,
                             dino_model, args.eval_network_iteration, load_existing_conf=True)

        bg = torch.ones(3, device=device) if model_params.white_background else torch.zeros(3, device=device)
        render_args_l0 = [pipeline_params, bg, *render_args_no_l_post]

        output_dir = os.path.join(args.output_root, dataset_reader.dataset_name,
                                  dataset_reader.get_full_scene_name(),
                                  model_params.localizer_name)

        datapacks = evaluate_coarse_loc_2d3d(scene, dataset_reader, encdec_params, loc_params,
                                             output_dir, render_args_l0,
                                             visualize_every=args.visualize_every)

        summary_lines = [f"----- {scene_name} -----"]
        for j, datapack in enumerate(datapacks):
            eval_metrics = datapack.get_eval_metrics([(5.0, 5.0), (10.0, 10.0)])
            phase_label = "2D-3D" if j == 0 else f"2D-2D {j}"
            summary_lines.append(f"[{phase_label}]  Median dR: {eval_metrics.dR_median:.3f}°  |  "
                                 f"Median dt: {eval_metrics.dt_median:.2f}cm")
        summary_lines.append(f"Results saved to {output_dir}")
        add_summary("\n".join(summary_lines))

        del scene
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(f"[{scene_name}] Done.")

    add_summary("Train & Evaluate Coarse Localization complete for all 7-Scenes.")
