import sys

import torch

from dataset_specific.cambridge_landmarks.datareader_cambridge import DatareaderCambridge
from argparse import ArgumentParser

from arguments import get_args_from_json
from dataset_specific.cambridge_landmarks.scene_names import scene_names
from fgs_loc_utils.fm_model_utils import load_dinov2_model

from localization.evaluation.evaluate_scene import evaluate_scene_coarse
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = ArgumentParser(description="Coarse Localization Evaluation for Cambridge Landmarks")

    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=-1)
    parser.add_argument("--network_iteration", type=int, default=-1)
    parser.add_argument("--scene_names", type=str, nargs='+', default=[])
    parser.add_argument("--output_root", type=str,
                        default="outputs/coarse_loc_2d3d")
    parser.add_argument("--visualize_every", type=int, default=100)
    parser.add_argument("--quiet", action="store_true")
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("eval_coarse_loc_cambridge", args.log_dir)

    if not args.scene_names:
        args.scene_names = scene_names

    try:
        torch.cuda.set_device(args.device_id)
        logger.info("Set device to %s", torch.cuda.current_device())
    except RuntimeError:
        logger.warning(f"Not valid cuda device ID {args.device_id}. Defaulting to 0.")
        torch.cuda.set_device(0)
    device = torch.device('cuda')

    # ── Parse config ──────────────────────────────────────────────────────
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

    # Load DINOv2 model (frozen feature extractor)
    dino_model, patch_size = load_dinov2_model(encdec_params, device)

    # Recall thresholds as (dt [cm], dR [deg]) pairs
    thresholds = [(5.0, 5.0), (10.0, 10.0)]

    # ── Loop over scenes ──────────────────────────────────────────────────
    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        logger.info(f"Evaluating Coarse Localization for Scene: {scene_name}")

        dataset_params.scene_name = scene_name
        dataset_params.seq_no = -1
        dataset_params.max_test_cam = -1
        dataset_reader = DatareaderCambridge(dataset_params)

        evaluate_scene_coarse(dataset_reader, model_params, opt_params, pipeline_params,
                              encdec_params, matcher_opt_params, loc_params, dino_model, device,
                              args.output_root, thresholds,
                              load_iteration=args.load_iteration,
                              network_iteration=args.network_iteration,
                              visualize_every=args.visualize_every)

        logger.info(f"Scene {scene_name} done.")

    add_summary("Coarse localization evaluation complete for all Cambridge Landmarks scenes.")
