import gc
import os, sys
import random

import torch
from scene.scene import Scene

from dataset_specific.cambridge_landmarks.datareader_cambridge import DatareaderCambridge
from argparse import ArgumentParser

from arguments import get_args_from_json
from dataset_specific.cambridge_landmarks.scene_names import scene_names
from fgs_loc_utils.fm_model_utils import load_dinov2_model

from keygaussian_matching.kg_extraction import KeyGaussianExtraction, extract_key_gaussians
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = ArgumentParser(description="Key Gaussian Extraction for Cambridge Landmarks")

    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=-1)
    parser.add_argument("--scene_names", type=str, nargs='+', default=[])
    parser.add_argument("--max_cams_for_kg_extract", type=int, default=2000)
    parser.add_argument("--max_cams_for_med_depth", type=int, default=200)
    parser.add_argument("--med_depth_downsample", type=float, default=8.0)
    add_logging_args(parser)
    args = parser.parse_args(sys.argv[1:])
    setup_logging("kg_extraction_cambridge", args.log_dir)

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

    bg = torch.ones(3) if model_params.white_background else torch.zeros(3)
    bg = bg.to(device)

    max_cams_for_kg_extract = args.max_cams_for_kg_extract

    # ── Loop over scenes ──────────────────────────────────────────────────
    for scene_name in args.scene_names:
        torch.cuda.empty_cache()
        logger.info(f"Key Gaussian Extraction for Scene: {scene_name}")

        # 1. Build datareader for this scene
        dataset_params.scene_name = scene_name
        dataset_params.seq_no = -1
        dataset_params.full_scene_name = ''
        dataset_params.max_test_cam = -1
        dataset_reader = DatareaderCambridge(dataset_params)

        # 2. Load trained 3DGS scene (no networks yet)
        scene = Scene(model_params, dataset_reader, opt_params, device=device, load_iteration=args.load_iteration, load_only='train')

        train_cams = scene.getTrainCameras()
        gaussians = scene.gaussians

        # 3. Create KeyGaussianExtraction and evaluate median depth
        kg_extractor = KeyGaussianExtraction(loc_params, pipeline_params, gaussians, bg)

        med_depth_cams = random.sample(train_cams, min(args.max_cams_for_med_depth, len(train_cams)))
        with torch.no_grad():
            kg_extractor.evaluate_med_depth(med_depth_cams, args.med_depth_downsample)
        logger.info(f"Median depth for {scene_name}: {kg_extractor.med_depth:.4f}")

        # 4. Extract key Gaussians
        key_gs_idxs = extract_key_gaussians(kg_extractor, train_cams, max_cams_for_kg_extract)
        add_summary(f"[{scene_name}] {key_gs_idxs.shape[0]} key Gaussians extracted (median depth {kg_extractor.med_depth:.4f})")

        net_dir = scene.get_network_save_dir(model_params.localizer_name, network_iter = None)
        save_path = os.path.join(net_dir, "sparse_field_metadata.pth")
        
        # 4-1. Save it to kidx_save_path
        torch.save({
        'key_gs_idxs': key_gs_idxs,
        'med_depth': torch.tensor(kg_extractor.med_depth, device=device).float()
        }, save_path)
        logger.info(f"Saved key Gaussian indices to {save_path}")

        # 5. Setup matching networks (load DINOv2, initialize network modules)
        dino_model, patch_size = load_dinov2_model(encdec_params, device)
        scene.setup_networks(model_params.localizer_name, encdec_params, matcher_opt_params, dino_model, None)

        # 6. Store key Gaussian indices into the SparseFeatureField
        sparse_3d_opt = scene.sparse_3d_optimizer
        sparse_3d_opt.setup_sparse_features(key_gs_idxs, torch.tensor(kg_extractor.med_depth, device=device).float())
        sparse_3d_field = sparse_3d_opt.network
        logger.info(f"Stored {sparse_3d_field.N_k} key Gaussian indices in SparseFeatureField")

        # 7. Save (Gaussian checkpoint + networks at iteration 0)
        scene.save(scene.loaded_iter, model_params.localizer_name, network_iteration=0)
        logger.info(f"Scene {scene_name} saved successfully.")

        # Cleanup
        del scene, gaussians, kg_extractor, dino_model, sparse_3d_field, key_gs_idxs
        gc.collect()
        torch.cuda.empty_cache()

    add_summary("Key Gaussian extraction complete for all scenes.")
