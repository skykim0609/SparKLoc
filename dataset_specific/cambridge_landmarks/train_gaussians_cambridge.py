import sys

import torch
from scene.scene import Scene

from dataset_specific.cambridge_landmarks.datareader_cambridge import DatareaderCambridge
from argparse import ArgumentParser
from gs_utils.general_utils import safe_state, get_iterations

from arguments import get_args_from_json
from dataset_specific.cambridge_landmarks.scene_names import scene_names

from training.train_gaussians import train_gaussians
import gc
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")

    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument("--test_rate", type=float, default=0.1)  # test every test_rate * total_iter iterations
    parser.add_argument("--checkpoint_rate", type=float, default=0.5)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=None)
    parser.add_argument("--scene_names", type=str, nargs='+', default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("train_gaussians_cambridge", args.log_dir)

    if not args.scene_names:
        args.scene_names = scene_names

    load_iteration = args.load_iteration
    if load_iteration == 0:
        load_iteration = None
    try:
        torch.cuda.set_device(args.device_id)
        logger.info("Set device to %s", torch.cuda.current_device())
    except RuntimeError:
        logger.warning(f"Not valid cuda device ID {args.device_id}. Defaulting to 0.")
        torch.cuda.set_device(0)
    device= torch.device('cuda')

    config_path = args.config_path
    params = get_args_from_json(parser, config_path)

    model_params = params.model_params
    pipeline_params = params.pipeline_params
    dataset_params = params.dataset_params
    opt_params = params.optimization_params

    max_iter = opt_params.iterations
    test_iterations = get_iterations(max_iter, args.test_rate)
    checkpoint_iterations = get_iterations(max_iter, args.checkpoint_rate)
    checkpoint_iterations.insert(0, 30000)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    model_params.eval = False  # Gaussians stay trainable

    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        dataset_params.scene_name = scene_name
        dataset_reader = DatareaderCambridge(dataset_params)
        logger.info(f"Training F3DGS for Scene {scene_name}")
        scene = Scene(model_params, dataset_reader, opt_params, device = device, load_iteration=load_iteration, remove_existing=False)
        train_gaussians(scene, pipeline_params, test_iterations, checkpoint_iterations, debug_from=args.debug_from)
        torch.cuda.empty_cache()
        logger.info(f"Scene {scene_name} done.")

        del scene
        gc.collect()

    add_summary("Training complete.")
