from scene.datareader_base import DatareaderBase
from scene.dataset_readers import readColmapCameras, getNerfppNorm
from scene.scene_info import SceneInfo
from scene.colmap_loader import *
import os
import random

from arguments import DatasetParams
import logging

logger = logging.getLogger(__name__)

class DatareaderCambridge(DatareaderBase):
    def __init__(self, dp : DatasetParams):
        super().__init__(dp)

    def synthesize_and_validate_directory_names(self, dp : DatasetParams):
        if not self.image_dir:
            self.image_dir = self._synthesize_directory_name(dp, "image", order = 'sd') # scene_name -> image_folder_name
        assert os.path.exists(self.image_dir), f"{self.image_dir} does not exist"
        if not self.colmap_dir:
            self.colmap_dir = self._synthesize_directory_name(dp, "colmap", order = 'sd') # scene_name -> colmap_folder_name
        assert os.path.exists(self.colmap_dir), f"{self.colmap_dir} does not exist"
        self.colmap_files = self._check_colmap_directory(self.colmap_dir)
        if self.colmap_files is None:
            logger.warning(f"{self.colmap_dir} is not a proper colmap directory..")
            if not dp.colmap_folder_hints:
                logger.warning("Please set dataset_params.colmap_dir properly and retry.")
            for hint in dp.colmap_folder_hints:
                colmap_dir_candidate = os.path.join(self.colmap_dir, hint)
                self.colmap_files = self._check_colmap_directory(colmap_dir_candidate)
                if self.colmap_files:
                    self.colmap_dir = colmap_dir_candidate
                    logger.info(f"Using Colmap directory {self.colmap_dir}.")
                    break
        if self.colmap_files is None:
            logger.error(f"No COLMAP model found under {self.colmap_dir}")
            return

    def load_scene_info(self, eval : bool, llffhold  = 8, load_only = None)->SceneInfo:
        load_image =  (self.dataset_params.load_image_at == "info")
        load_target = ["train", "test"] if load_only is None else [load_only]
        scene_dir = os.path.join(self.root_dir, self.scene_name)
        f_train_path = os.path.join(scene_dir, "dataset_train.txt")
        f_test_path = os.path.join(scene_dir, "dataset_test.txt")   

        with open(f_test_path, 'r') as f_test:
            lines = f_test.read().splitlines()
            test_image_names = [line.split(' ')[0] for line in lines if line.startswith('seq')]
        with open(f_train_path, 'r') as f_train:
            train_images = f_train.read().splitlines()
            train_image_names = [line.split(' ')[0] for line in train_images if line.startswith('seq')]

        colmap_dir = self.colmap_dir
        image_dir = self.get_image_dir()

        ply_prefix = self.dataset_params.ply_prefix
        cam_extrinsics = read_extrinsics_bin_text(colmap_dir, "images")
        cam_intrinsics = read_intrinsics_bin_text(colmap_dir, "cameras")
        points = read_points3D_bin_text(colmap_dir, ply_prefix)

        train_cam_extrinsics = {}
        test_cam_extrinsics = {}

        for key, extr in cam_extrinsics.items():
            if extr.name in test_image_names:
                test_cam_extrinsics[key] = extr
            elif extr.name in train_image_names:
                train_cam_extrinsics[key] = extr
        
        if self.dataset_params.max_test_cam >= 0:
            max_test_cam = min(self.dataset_params.max_test_cam, len(test_cam_extrinsics))
            test_cam_extrinsics = {key : test_cam_extrinsics[key] for key in random.sample(list(test_cam_extrinsics.keys()), max_test_cam)}
        logger.info(f"{len(train_cam_extrinsics)} train cameras, {len(test_cam_extrinsics)} test cameras.")
        
        train_cam_infos = []
        test_cam_infos = []

        if train_cam_extrinsics and "train" in load_target:
            logger.info("Loading train camera infos...")
            train_cam_infos = readColmapCameras(cam_extrinsics= train_cam_extrinsics, cam_intrinsics=cam_intrinsics,
                                            images_folder=image_dir,
                                            load_image=load_image, use_mask = self.dataset_params.use_mask)
        if test_cam_extrinsics and "test" in load_target:
            logger.info("Loading test camera infos...")
            test_cam_infos = readColmapCameras(cam_extrinsics= test_cam_extrinsics, cam_intrinsics=cam_intrinsics,
                                            images_folder=image_dir,
                                            load_image=load_image, use_mask = self.dataset_params.use_mask)
        elif eval:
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
