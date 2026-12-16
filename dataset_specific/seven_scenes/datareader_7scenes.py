from scene.datareader_base import DatareaderBase
from scene.dataset_readers import readColmapCameras, getNerfppNorm
from scene.scene_info import SceneInfo
from scene.colmap_loader import *
import os

from arguments import DatasetParams
import random
import logging

logger = logging.getLogger(__name__)

class Datareader7Scenes(DatareaderBase):
    def __init__(self, dp : DatasetParams):
        super().__init__(dp)

    def get_train_and_test_seqs(self, image_dir):
        test_seqs = []
        train_seqs = []
        try:
            f_train_seqs = open(os.path.join(image_dir, "TrainSplit.txt"))
            for line in f_train_seqs:
                line = line.strip()  # remove trailing whitespace/newlines
                if line.startswith('sequence'):
                    num = int(line.replace('sequence', ''))
                    train_seqs.append(f'seq-{num:02d}')
            f_test_seqs = open(os.path.join(image_dir, "TestSplit.txt"))
            for line in f_test_seqs:
                line = line.strip()  # remove trailing whitespace/newlines
                if line.startswith('sequence'):
                    num = int(line.replace('sequence', ''))
                    test_seqs.append(f'seq-{num:02d}')
        except FileNotFoundError:
            logger.warning(f"Cannot find TrainSplit.txt / TestSplit.txt under {image_dir}. Defaulting to no split.")
            train_seqs = [f for f in os.listdir(image_dir) if
                          os.path.isdir(os.path.join(image_dir, f)) and "seq-" in f]  # seq-01, seq-02 ...
            test_seqs = []
        return train_seqs, test_seqs

    def load_scene_info(self, eval : bool, llffhold  = 8, load_only = None)->SceneInfo:
        load_image =  (self.dataset_params.load_image_at == "info")
        load_target = ["train", "test"] if load_only is None else [load_only]
        use_train_test_split = self.dataset_params.use_train_test_split
        colmap_dir = self.colmap_dir
        image_dir = self.image_dir
        # load colmap files
        ply_prefix = self.dataset_params.ply_prefix
        cam_extrinsics = read_extrinsics_bin_text(colmap_dir, "images")
        cam_intrinsics = read_intrinsics_bin_text(colmap_dir, "cameras")
        points = read_points3D_bin_text(colmap_dir, ply_prefix)
        if use_train_test_split and self.dataset_params.seq_no < 0:
            # 7-scenes divide it with train_seqs
            logger.info("Using TrainSplit.txt / TestSplit.txt to divide train/test data..")
            train_seqs, test_seqs = self.get_train_and_test_seqs(image_dir)
        # now iterate over cam_extrinsics
        train_cam_extrinsics = {}
        test_cam_extrinsics = {}
        if not load_image:
            logger.info("Warning : Selected load_image = False During scene_info loading. It is postponed to camera loading phase")
        if use_train_test_split and self.dataset_params.seq_no < 0:
            logger.info("Separating Train/Test Cameras")
            for key, extr in cam_extrinsics.items():
                seq_name = extr.name.split('/')[0]
                if seq_name in train_seqs:
                    train_cam_extrinsics[key] = extr
                elif seq_name in test_seqs:
                    test_cam_extrinsics[key] = extr
        else:
            logger.info("Using all cameras as train cameras")
            train_cam_extrinsics = cam_extrinsics
            test_cam_extrinsics = {}
        if self.dataset_params.max_test_cam >= 0:
            max_test_cam = min(self.dataset_params.max_test_cam, len(test_cam_extrinsics))
            logger.info("Loading max test cameras of %s", max_test_cam)
            if max_test_cam > 0:
                test_cam_extrinsics = {key : test_cam_extrinsics[key] for key in random.sample(list(test_cam_extrinsics.keys()), max_test_cam)}
            else:
                test_cam_extrinsics = {}
        logger.info(f"{len(train_cam_extrinsics)} train cameras, {len(test_cam_extrinsics)} test cameras.")
        logger.info("Loading train camera infos...")
        if "train" in load_target:
            train_cam_infos = readColmapCameras(cam_extrinsics= train_cam_extrinsics, cam_intrinsics=cam_intrinsics,
                                               images_folder=image_dir,
                                               load_image=load_image, use_mask = False)
        else:
            train_cam_infos = []
        if test_cam_extrinsics and "test" in load_target:
            logger.info("Loading test camera infos...")
            test_cam_infos = readColmapCameras(cam_extrinsics= test_cam_extrinsics, cam_intrinsics=cam_intrinsics,
                                               images_folder=image_dir,
                                               load_image=load_image, use_mask = False)
        else:
            test_cam_infos = []
        if (not test_seqs) and eval:
            train_cam_infos.sort(key = lambda x : x.image_name)
            train_cam_infos_tmp = [c for idx, c in enumerate(train_cam_infos) if idx % llffhold != 2]
            test_cam_infos = [c for idx, c in enumerate(train_cam_infos) if idx % llffhold == 2]
            train_cam_infos = train_cam_infos_tmp
        pcd, ply_path = self.store_ply(colmap_dir, ply_prefix, points)
        nerf_normalization = getNerfppNorm(train_cam_infos if train_cam_infos else test_cam_infos)
        scene_info = SceneInfo(point_cloud=pcd,
                               train_cameras=train_cam_infos,
                               test_cameras=test_cam_infos,
                               nerf_normalization=nerf_normalization,
                               ply_path=ply_path)
        return scene_info
