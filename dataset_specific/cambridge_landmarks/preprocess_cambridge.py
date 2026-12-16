"""Preprocess Cambridge Landmarks scenes.

Per scene: convert ``reconstruction.nvm`` to a COLMAP model in ``<scene>/<colmap_folder_name>/`` (see
``nvm_to_colmap``; skipped when a model is already there unless ``--overwrite_colmap``), then write the
undistorted, CLAHE-equalised images and their masks (R: no dynamic object, G: not sky, B: valid after
undistortion) to ``<scene>/<proc_folder_name>/``. Masks need detectron2 + Mask2Former (separate env);
``--colmap_only`` stops after the conversion.
"""
import os

import cv2, torch
import numpy as np
from argparse import ArgumentParser

from tqdm import tqdm

from scene.colmap_loader import read_colmap_bin_text
from dataset_specific.cambridge_landmarks.nvm_to_colmap import convert_nvm_to_colmap
from dataset_specific.preprocess.image_preprocess import preprocess_image
from dataset_specific.preprocess.mask_generation import stuff_masker, generate_stuff_and_sky_mask
from dataset_specific.cambridge_landmarks.scene_names import scene_names as all_scene_names
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)


def has_colmap_model(colmap_folder: str) -> bool:
    """True if ``colmap_folder`` holds cameras / images / points3D (``.bin`` or ``.txt``)."""
    return all(any(os.path.exists(os.path.join(colmap_folder, f"{name}.{ext}")) for ext in ("bin", "txt"))
               for name in ("cameras", "images", "points3D"))


def prepare_colmap_model(scene_folder: str, colmap_folder_name: str, overwrite: bool) -> str:
    """Convert the scene's NVM reconstruction to COLMAP unless a model already exists.

    Args:
        scene_folder: Original scene folder (holds ``reconstruction.nvm``).
        colmap_folder_name: COLMAP folder inside ``scene_folder``.
        overwrite: Re-convert even if a model exists.

    Returns:
        The COLMAP folder.
    """
    colmap_folder = os.path.join(scene_folder, colmap_folder_name)
    if overwrite or not has_colmap_model(colmap_folder):
        convert_nvm_to_colmap(scene_folder, colmap_folder_name)
    else:
        logger.info(f"Using the existing COLMAP model in {colmap_folder} (--overwrite_colmap to re-convert).")
    return colmap_folder


def preprocess_cambridge_dataset(dataset_root : str, scene_name : str, proc_folder_name : str, masker : stuff_masker,
                                 colmap_folder_name : str = "colmap"):
    logger.info(f"Preprocessing Cambridge Landmarks dataset for scene {scene_name}.")
    scene_folder = os.path.join(dataset_root, scene_name)
    proc_folder = os.path.join(scene_folder, proc_folder_name)
    if not os.path.exists(proc_folder):
        os.makedirs(proc_folder)
    logger.info("Scene folder : %s", scene_folder)
    logger.info("Processed data will be saved to : %s", proc_folder)    

    colmap_folder = os.path.join(scene_folder, colmap_folder_name)

    cams, imgs, pts = read_colmap_bin_text(colmap_folder)

    # CLAHE histogram equaliser 
    hist_equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    pbar = tqdm(imgs, desc = f"Processing images in scene {scene_name}")
    update_interval = 5
    for i, img_idx in enumerate(imgs):
        colmap_img = imgs[img_idx]
        mask_name = colmap_img.name.split('.')[0] + '.mask.png' 
        mask_path = os.path.join(proc_folder, mask_name)
        proc_img_path= os.path.join(proc_folder, colmap_img.name)
        if (i - 1) % update_interval == 0:
            pbar.update(5)
            pbar.set_postfix(image_name=colmap_img.name)
        colmap_cam = cams[colmap_img.camera_id]

        undist_img, undist_mask = preprocess_image(colmap_cam, colmap_img, scene_folder, hist_equalizer)
        stuff_mask, sky_mask = generate_stuff_and_sky_mask(undist_img, masker)
        torch.cuda.empty_cache()
        # stack three masks
        mask = (stuff_mask, sky_mask, undist_mask)
        mask_stack = np.stack(mask, axis=2)  # H x W x 3

        if not os.path.exists(os.path.dirname(mask_path)):
            os.makedirs(os.path.dirname(mask_path))
        
        cv2.imwrite(mask_path, cv2.cvtColor(mask_stack, cv2.COLOR_RGB2BGR))
        cv2.imwrite(proc_img_path, cv2.cvtColor(undist_img, cv2.COLOR_RGB2BGR))

if  __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to Cambridge Landmarks dataset root")
    parser.add_argument("--proc_folder_name", type=str, default = "processed",
                        help="Folder name of output preprocessed data")
    parser.add_argument("--scene_names", nargs='+', type=str, default=[],
                        help="Scenes to preprocess (default: all five Cambridge Landmarks scenes)")
    parser.add_argument("--colmap_folder_name", type=str, default="colmap",
                        help="COLMAP model folder inside each scene (written from reconstruction.nvm)")
    parser.add_argument("--overwrite_colmap", action="store_true",
                        help="Re-convert reconstruction.nvm even if the COLMAP folder already holds a model")
    parser.add_argument("--colmap_only", action="store_true",
                        help="Only write the COLMAP model (no images / masks; does not need detectron2)")
    parser.add_argument("--mask2former_root", type=str, default=None,
                        help="Mask2Former checkout (default: $MASK2FORMER_ROOT)")
    parser.add_argument("--mask2former_weights", type=str, default=None,
                        help="Checkpoint (default: <mask2former_root>/model_final_f07440.pkl)")
    add_logging_args(parser)
    args = parser.parse_args()
    setup_logging("preprocess_cambridge", args.log_dir)
    try:
        torch.cuda.set_device(args.device_id)
        logger.info("Set device to %s", torch.cuda.current_device())
    except RuntimeError:
        logger.warning(f"Not valid cuda device ID {args.device_id}. Defaulting to 0.")
        torch.cuda.set_device(0)
    device= torch.device('cuda')


    scene_names = args.scene_names if args.scene_names else all_scene_names

    for scene_name in scene_names:
        prepare_colmap_model(os.path.join(args.data_root, scene_name), args.colmap_folder_name, args.overwrite_colmap)
    add_summary(f"COLMAP models ({args.colmap_folder_name}/) ready for: {', '.join(scene_names)}")
    if args.colmap_only:
        raise SystemExit(0)

    masker = stuff_masker(args.mask2former_root, args.mask2former_weights).cuda()
    masker.eval()

    for scene_name in scene_names:
        preprocess_cambridge_dataset(args.data_root, scene_name, args.proc_folder_name, masker,
                                     args.colmap_folder_name)
    add_summary(f"Images and masks ({args.proc_folder_name}/) written for: {', '.join(scene_names)}")
