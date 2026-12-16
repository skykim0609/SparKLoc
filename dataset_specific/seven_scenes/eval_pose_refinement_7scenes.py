import sys

import torch

from dataset_specific.seven_scenes.datareader_7scenes import Datareader7Scenes
from argparse import ArgumentParser

from arguments import get_args_from_json
from dataset_specific.seven_scenes.scene_names import scene_names
from fgs_loc_utils.fm_model_utils import load_dinov2_model
from localization.pose_refinement.mast3r_utils import load_mast3r_model_from_dir
from localization.pose_refinement.dedode_utils import load_extractor, load_matcher

from localization.evaluation.evaluate_scene import evaluate_scene_full
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = ArgumentParser(description="Pose Refinement Evaluation for 7-Scenes (MASt3R)")

    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=-1)
    parser.add_argument("--network_iteration", type=int, default=-1,
                        help="Matcher checkpoint used when coarse localization has to be run (-1 = latest).")
    parser.add_argument("--scene_names", type=str, nargs='+', default=[])
    parser.add_argument("--output_root", type=str,
                        default="outputs/pose_refinement")
    parser.add_argument("--coarse_output_root", type=str,
                        default="outputs/coarse_loc_2d3d",
                        help="Root directory of saved coarse localization results. "
                             "Missing results are computed and saved here.")
    parser.add_argument("--refiner", type=str, default="mast3r", choices=["mast3r", "dedode"],
                        help="Pose refinement backend: 'mast3r' or 'dedode' (DeDoDe + LightGlue).")
    parser.add_argument("--visualize_every", type=int, default=10)
    parser.add_argument("--quiet", action="store_true")
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("eval_pose_refinement_7scenes", args.log_dir)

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

    # Load pose refinement backend model(s)
    if args.refiner == "dedode":
        logger.info("Loading DeDoDe extractor and LightGlue matcher.")
        refiner_model = (load_extractor(device), load_matcher(device))
    else:
        assert loc_params.mast3r_chk_dir, \
            "Please set 'mast3r_chk_dir' in localization_params (config JSON)."
        logger.info(f"Loading MASt3R model from: {loc_params.mast3r_chk_dir}")
        refiner_model = load_mast3r_model_from_dir(loc_params.mast3r_chk_dir, device)

    # Recall thresholds as (dt [cm], dR [deg]) pairs
    thresholds = [(2.0, 2.0), (5.0, 5.0)]

    # ── Loop over scenes ──────────────────────────────────────────────────
    processed_scenes = []
    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        logger.info(f"Pose Refinement Evaluation for Scene: {scene_name}  [refiner={args.refiner}]")

        dataset_params.scene_name = scene_name
        dataset_params.seq_no = -1
        dataset_params.full_scene_name = ''
        dataset_params.max_test_cam = -1
        dataset_reader = Datareader7Scenes(dataset_params)

        evaluate_scene_full(dataset_reader, model_params, opt_params, pipeline_params,
                            encdec_params, matcher_opt_params, loc_params, dino_model,
                            refiner_model, args.refiner, device,
                            args.coarse_output_root, args.output_root, thresholds,
                            load_iteration=args.load_iteration,
                            network_iteration=args.network_iteration,
                            visualize_every=args.visualize_every)

        logger.info(f"Scene '{scene_name}' done.")
        processed_scenes.append(scene_name)

    add_summary("Pose refinement evaluation complete for all requested 7-Scenes.")
    add_summary(f"Processed scenes: {processed_scenes}")
