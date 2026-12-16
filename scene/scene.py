from argparse import Namespace
import os
import random
import torch
import json

import shutil
from typing import Optional

from arguments.param_group import json_to_namespace
from gs_utils.system_utils import searchForMaxIteration
from .gaussian_model import GaussianModel
from gs_utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from arguments import ModelParams, OptimizationParams, MatcherOptParams, EncDecParams, namespace_to_json
from .datareader_base import DatareaderBase
from scene.networks.dino_collector import DinoCollector
from fgs_loc_utils.fm_model_utils import DinoVisionTransformer
from .networks.net_optimizer import Coarse2DOptimizer, Sparse3DOptimizer, AttnMatcherOptimizer
import logging

logger = logging.getLogger(__name__)

class Scene:
    def __init__(self, model_params : ModelParams, datareader : DatareaderBase, opt_params : OptimizationParams,
                  device = torch.device("cuda"), load_iteration = None,  shuffle=True, remove_existing = False, resolution_scales=[1.0], load_only = None):
        self.device = device
        self.model_name = model_params.model_postfix
        self.model_path = os.path.join(model_params.model_path, datareader.get_full_scene_name(), self.model_name)
        if load_iteration is None and os.path.exists(self.model_path) and remove_existing:
            logger.info("Removing existing model path: {}".format(self.model_path))
            shutil.rmtree(self.model_path)

        os.makedirs(self.model_path, exist_ok=True)

        # Set parameters
        self.params = Namespace(model_params = model_params, opt_params = opt_params, dataset_params = datareader.dataset_params)
        param_file_path = os.path.join(self.model_path, "params.json")
        namespace_to_json(self.params, param_file_path)

        # Determine iteration
        if load_iteration == -1:
            self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "saved_model"))
        else:
            self.loaded_iter = load_iteration

        # if not a brand-new model, load saved parameters
        if self.loaded_iter is not None:
            self.params = json_to_namespace(json.load(open(param_file_path, 'r')))
            model_params = self.params.model_params
            opt_params = self.params.opt_params
            max_test_cam = datareader.dataset_params.max_test_cam
            datareader.dataset_params = self.params.dataset_params
            datareader.dataset_params.max_test_cam = max_test_cam

        # Load Gaussians
        self.gaussians = GaussianModel(model_params.sh_degree, model_params.dim_l_app, self.device, act_hidden_dim = model_params.act_hidden_dim,
                                         use_sh_coeffs = model_params.use_sh_coeffs)
        if load_iteration is not None:
            self.load_gaussian_model(model_params, opt_params)
        if model_params.eval:
            self.gaussians.deactivate_gradient()

        # Camerainfo & scene info
        self.train_cameras = {}
        self.test_cameras = {}
        scene_info = datareader.load_scene_info(model_params.eval, llffhold=8, load_only = load_only)

        if self.loaded_iter is None: # First time.
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply"), 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)
        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling
        self.cameras_extent = float(scene_info.nerf_normalization["radius"])
        load_image = (datareader.dataset_params.load_image_at == "camera")
        for resolution_scale in resolution_scales:
            logger.info("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, model_params, scene_scale = self.cameras_extent, load_image=load_image)
            logger.info("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, model_params, scene_scale = self.cameras_extent, load_image=load_image)

        if self.loaded_iter is None:
            logger.info("Gaussians created from Colmap pointcloud")
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, scene_info.train_cameras)

        # Placeholders for network optimizers
        self.dino_feature_collector = None
        self.coarse_2d_optimizer = None
        self.sparse_3d_optimizer = None
        self.attn_matcher_optimizer = None
        self.loc_network_configs = Namespace()
    
    def get_params(self):
        return self.params.model_params, self.params.opt_params, self.params.dataset_params

    def setup_networks(self, localizer_name : str, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams, dino_model : DinoVisionTransformer,
                       network_iteration : Optional[int] = None, load_existing_conf : bool = True, load_field_data_from : Optional[str] = None) -> None:
        if self.loaded_iter is not None:
            network_dir = self.get_network_save_dir(localizer_name, self.loaded_iter, None)
            self.loc_network_configs = Namespace(encdec_params = encdec_params, matcher_opt_params = matcher_opt_params)
            loc_config_file_path = os.path.join(network_dir, "params.json")
            if os.path.exists(loc_config_file_path) and load_existing_conf:
                self.loc_network_configs = json_to_namespace(json.load(open(loc_config_file_path, 'r')))
                encdec_params = self.loc_network_configs.encdec_params
                matcher_opt_params = self.loc_network_configs.matcher_opt_params
            else:
                namespace_to_json(self.loc_network_configs, loc_config_file_path)
        # Shallow fusion layers first, the deep layer last (the order Coarse2DDecoder expects).
        self.dino_feature_collector = DinoCollector(dino_model.eval(), [*encdec_params.dino_shallow_layers, encdec_params.vit_layer_index])
        self.coarse_2d_optimizer = self.load_coarse_2d_decoder(localizer_name, encdec_params, matcher_opt_params, network_iteration)
        self.sparse_3d_optimizer = self.load_sparse_3d_field(localizer_name, encdec_params, matcher_opt_params, network_iteration)
        if network_iteration is None and load_field_data_from is not None:
            load_net_dir = self.get_network_save_dir(load_field_data_from, self.loaded_iter, None)
            metadata_path = os.path.join(load_net_dir, "sparse_field_metadata.pth")
            logger.info("Loading Sparse Field Initialization from %s", metadata_path)
            sparse_metadata = torch.load(metadata_path, weights_only = True, map_location = self.device)
            self.sparse_3d_optimizer.setup_sparse_features(sparse_metadata['key_gs_idxs'], sparse_metadata['med_depth'])
        self.attn_matcher_optimizer = self.load_attn_matcher(localizer_name, encdec_params, matcher_opt_params, network_iteration)
    
    def get_save_dir(self, iteration = None):
        if iteration is None:
            iteration = self.loaded_iter
        if iteration is None: 
            return None
        return os.path.join(self.model_path, "saved_model/iteration_{}".format(iteration))

    def get_network_save_dir(self, localizer_name : str, gs_iter = None, network_iter : Optional[int] = -1):
        assert gs_iter is not None or self.loaded_iter is not None
        gs_save_dir = self.get_save_dir(gs_iter)
        network_dir = os.path.join(gs_save_dir, localizer_name)
        os.makedirs(network_dir, exist_ok=True)
        if network_iter is None: # First time.
            return network_dir
        elif network_iter < 0: # Max iteration
            network_iter = searchForMaxIteration(network_dir)
        if network_iter is None: # Not found.
            return network_dir
        return os.path.join(network_dir, f"iteration_{network_iter}")

    def load_gaussian_model(self, model_params, opt_params : OptimizationParams):
        logger.info("Loading trained model at iteration {}".format(self.loaded_iter))
        gaussian_save_dir = self.get_save_dir(self.loaded_iter)
        checkpoint_path = os.path.join(gaussian_save_dir, "gaussian_model.pth")
        logger.info("Loading Gaussian model checkpoint from %s", checkpoint_path)
        self.gaussians.load_checkpoint(checkpoint_path, opt_params, model_params.eval)

    def load_coarse_2d_decoder(self, localizer_name : str, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams, network_iteration : Optional[int] = None):
        D_pre = self.dino_feature_collector.vit_model.embed_dim
        checkpoint_path = None
        if self.loaded_iter and network_iteration is not None:
            network_save_dir = self.get_network_save_dir(localizer_name, self.loaded_iter, network_iteration)
            checkpoint_path = os.path.join(network_save_dir, "coarse_2d_decoder.pth")
            if os.path.exists(checkpoint_path):
                logger.info("Loading Coarse 2D Decoder from %s", checkpoint_path)
            else:
                logger.warning(f"Coarse 2D Decoder is not found for {self.loaded_iter} iteration. Will initialize new one")
                checkpoint_path = None
        self.coarse_2d_optimizer = Coarse2DOptimizer(D_pre, encdec_params, matcher_opt_params, device = self.device, checkpoint=checkpoint_path)
        return self.coarse_2d_optimizer

    def load_sparse_3d_field(self, localizer_name : str, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams, network_iteration : Optional[int] = None):
        checkpoint_path = None
        if self.loaded_iter and network_iteration is not None:
            network_save_dir = self.get_network_save_dir(localizer_name, self.loaded_iter, network_iteration)
            checkpoint_path = os.path.join(network_save_dir, "sparse_3d_field.pth")
            if os.path.exists(checkpoint_path):
                logger.info("Loading Sparse 3D Field from %s", checkpoint_path)
            else:
                logger.warning(f"Sparse 3D Field is not found for {self.loaded_iter} iteration. Will initialize new one")
                checkpoint_path = None
        self.sparse_3d_optimizer = Sparse3DOptimizer(encdec_params, matcher_opt_params, device = self.device, checkpoint=checkpoint_path)
        if checkpoint_path is not None:
            self.sparse_3d_optimizer.network = self.sparse_3d_optimizer.network.to(self.device)
        return self.sparse_3d_optimizer

    def load_attn_matcher(self, localizer_name : str, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams, network_iteration : Optional[int] = None):
        checkpoint_path = None
        if self.loaded_iter and network_iteration is not None:
            network_save_dir = self.get_network_save_dir(localizer_name, self.loaded_iter, network_iteration)
            checkpoint_path = os.path.join(network_save_dir, "attn_matcher.pth")
            if os.path.exists(checkpoint_path):
                logger.info("Loading Attention Matcher from %s", checkpoint_path)
            else:
                logger.warning(f"Attention Matcher is not found for {self.loaded_iter} iteration. Will initialize new one")
                checkpoint_path = None
        self.attn_matcher_optimizer = AttnMatcherOptimizer(matcher_opt_params, encdec_params, device = self.device, checkpoint=checkpoint_path)
        return self.attn_matcher_optimizer

    def save_networks(self, localizer_name : str, network_iteration : int, gs_iter : Optional[int] = None):
        gs_iter = self.loaded_iter if gs_iter is None else gs_iter
        network_save_dir = self.get_network_save_dir(localizer_name, gs_iter, network_iteration)
        os.makedirs(network_save_dir, exist_ok=True)
        if self.coarse_2d_optimizer is not None:
            if self.coarse_2d_optimizer.iteration > 0:
                coarse_2d_path = os.path.join(network_save_dir, "coarse_2d_decoder.pth")
                logger.info("Saving Coarse 2D Decoder Checkpoint at {}".format(coarse_2d_path))
                self.coarse_2d_optimizer.save_state(coarse_2d_path)
        
        if self.sparse_3d_optimizer is not None: # We save it even if it has not been optimized.
            sparse_3d_path = os.path.join(network_save_dir, "sparse_3d_field.pth")
            logger.info("Saving Sparse 3D Field Checkpoint at {}".format(sparse_3d_path))
            self.sparse_3d_optimizer.save_state(sparse_3d_path)
        
        if self.attn_matcher_optimizer is not None:
            if self.attn_matcher_optimizer.iteration > 0:
                attn_matcher_path = os.path.join(network_save_dir, "attn_matcher.pth")
                logger.info("Saving Attention Matcher Checkpoint at {}".format(attn_matcher_path))
                self.attn_matcher_optimizer.save_state(attn_matcher_path)

    def save(self, iteration : int, localizer_name : Optional[str] = None, network_iteration : Optional[int] = None):
        gaussian_save_dir = self.get_save_dir(iteration)
        os.makedirs(gaussian_save_dir, exist_ok=True)
        gaussian_path = os.path.join(gaussian_save_dir, "gaussian_model.pth")
        logger.info(f"Saving Gaussian Checkpoint at {gaussian_path}")
        self.gaussians.save_checkpoint(iteration, gaussian_path)
        
        # Save network modules (coarse_2d_decoder, sparse_3d_field, attn_matcher) if they exist and have been optimized
        if localizer_name is not None and network_iteration is not None:
            network_save_dir = self.get_network_save_dir(localizer_name, iteration, network_iteration)
            os.makedirs(network_save_dir, exist_ok=True)
            
            if self.coarse_2d_optimizer is not None:
                if self.coarse_2d_optimizer.iteration > 0:
                    coarse_2d_path = os.path.join(network_save_dir, "coarse_2d_decoder.pth")
                    logger.info("Saving Coarse 2D Decoder Checkpoint at {}".format(coarse_2d_path))
                    self.coarse_2d_optimizer.save_state(coarse_2d_path)
            
            if self.sparse_3d_optimizer is not None: # We save it even if it has not been optimized.
                sparse_3d_path = os.path.join(network_save_dir, "sparse_3d_field.pth")
                logger.info("Saving Sparse 3D Field Checkpoint at {}".format(sparse_3d_path))
                self.sparse_3d_optimizer.save_state(sparse_3d_path)
            
            if self.attn_matcher_optimizer is not None:
                if self.attn_matcher_optimizer.iteration > 0:
                    attn_matcher_path = os.path.join(network_save_dir, "attn_matcher.pth")
                    logger.info("Saving Attention Matcher Checkpoint at {}".format(attn_matcher_path))
                    self.attn_matcher_optimizer.save_state(attn_matcher_path)
        
        return gaussian_save_dir

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]