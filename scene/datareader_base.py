import os
import numpy as np
from abc import ABC, abstractmethod
from arguments import DatasetParams
from scene.dataset_readers import fetchPly, storePly
import logging

logger = logging.getLogger(__name__)

class DatareaderBase(ABC):
    def __init__(self, dataset_params : DatasetParams):
        self.dataset_params = dataset_params
        self.root_dir = dataset_params.root_dir
        self.dataset_name = dataset_params.dataset_name
        self.colmap_dir = dataset_params.colmap_dir
        self.image_dir = dataset_params.image_dir
        self.scene_name = dataset_params.scene_name
        self.synthesize_and_validate_directory_names(dataset_params)

    # Also can be overridden
    def synthesize_and_validate_directory_names(self, dp : DatasetParams):
        if not self.image_dir:
            self.image_dir = self._synthesize_directory_name(dp, "image")
        assert os.path.exists(self.image_dir), f"{self.image_dir} does not exist"
        if not self.colmap_dir:
            self.colmap_dir = self._synthesize_directory_name(dp, "colmap")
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
            raise FileNotFoundError(f"No COLMAP model (cameras / images / points3D) found under {self.colmap_dir}")

    def _synthesize_directory_name(self, dp : DatasetParams, typename : str, order : str = 'ds'):
        typeval = getattr(dp, f"{typename}_folder_name")
        if typeval:
            if order == 'ds':
                dir_name = os.path.join(self.root_dir, typeval, self.scene_name)
            elif order == 'sd':
                dir_name = os.path.join(self.root_dir, self.scene_name, typeval)
            return dir_name
        else:
            dir_name = os.path.join(self.root_dir, self.scene_name)

    @staticmethod
    def _check_colmap_directory(colmap_dir):
        # Currently, only allows for 3 separate files to be inside the directory
        dir_files = os.listdir(colmap_dir)
        targets = ["cameras", "images", "points3D"]
        colmap_files = {}
        for target in targets:
            bin_file = target+".bin"
            txt_file = target+".txt"
            # bin file takes priority
            if bin_file in dir_files:
                colmap_files[target] = os.path.join(colmap_dir, bin_file)
            elif txt_file in dir_files:
                colmap_files[target] = os.path.join(colmap_dir, txt_file)
            else:
                logger.warning(f"Target {target} missing in colmap directory. Please specify proper colmap directory")
                return None
        return colmap_files

    def get_full_scene_name(self):
        return self.scene_name

    def get_colmap_dir(self):
        return self.colmap_dir

    def get_image_dir(self):
        return self.image_dir

    @abstractmethod
    def load_scene_info(self, eval, llffhold, load_only):
        return "load_scene_info MUST BE OVERRIDE"

    def store_ply(self, colmap_dir : str, ply_prefix : str, points : dict):
        ply_path = os.path.join(colmap_dir, f"{ply_prefix}.ply")
        if not os.path.exists(ply_path):
            logger.info("Converting points3d.bin to .ply, will happen only the first time you open the scene.")
            xyz = np.array([p.xyz for p in points.values()])
            rgb = np.array([p.rgb for p in points.values()])
            storePly(ply_path, xyz, rgb)
        try:
            pcd = fetchPly(ply_path)
        except Exception as exc:
            pcd = None
            logger.warning(f"No valid initial point cloud at {ply_path}: {exc}")
        return pcd, ply_path
