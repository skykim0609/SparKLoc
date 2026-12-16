from .param_group import ParamGroup

class DatasetParams(ParamGroup):
    # from lower override priority to higher override priority.
    # If higher overrider priority attributes are given, ignores the lower override priority attributes
    # Otherwise lower override priority attributes are used to synthesize the higher override priority attributes.
    def __init__(self, parser):
        self.dataset_name : str = "" # mandatory
        self.load_image_at : str = "camera"
        self.use_train_test_split : bool = True # if true, will try finding specification on "train camera" and "test camera" depending on dataset reader
        self.use_mask = False
        self.root_dir : str = ""
        self.colmap_folder_name : str = "colmap"
        self.image_folder_name : str = "scenes"
        self.ply_prefix : str = "points3D"
        self.colmap_folder_hints : list[str] = []
        self.scene_name : str = ""
        self.seq_no : int = -1 # -1 means use every sequence, specifically if train_test_split is set, we use it to divide the sequences accordingly.
        ############# Highest priority
        self.full_scene_name : str = "" # if scene_name is given and seq_no is not None, synthesize this
        self.image_dir : str = ""
        self.colmap_dir : str = ""
        ##### Test data config
        self.max_test_cam = -1
        super().__init__(parser, "Dataset Parameters")

class EncDecParams(ParamGroup):
    def __init__(self, parser):
        # DINOv2 backbone
        self.vit_type : str = "vitb"
        self.fm_checkpoint_dir : str = ""
        self.upsample_input_by: int = 2 # upsampling factor of the query image before the DINOv2 input transform

        # Descriptor space definitions
        self.D_coarse : int = 64
        
        # 2D coarse encoder parameters
        self.vit_layer_index : int = 9 # deep (identity) DINO layer
        self.dino_shallow_layers : list[int] = [2] # shallow DINO layers fused in for sub-token detail
        self.fusion_use_shuffle : bool = True # de-patchify shallow layers with a ConvShuffle before fusion
        self.downsample_rate : int = 8
        self.dropout_rate : float = 0.1

        # 3D coarse encoder parameters
        self.D_emb_3D : int = -1 # If < 0,  use D_coarse
        
        # Matcher parameters
        self.matcher_attn_heads : int = 4
        self.softmax_temperature : float = 0.1
        self.num_cross_attn_layers : int = 1
        self.W_default : int = 640
        super().__init__(parser, "Exp/Decoder Params")

class MatcherOptParams(ParamGroup):
    def __init__(self, parser):
        self.matcher_opt_iterations : int = 10000
        # loss weights
        self.lambda_matching = 1.0
        # matching loss: "dense" keeps every landmark projecting into a patch (multi-positive, with
        # neutral zones around each target); "sparse" is one-landmark-per-patch cross-entropy.
        self.matching_loss : str = "dense"
        self.loss_neutral_radius_px : float = 14.0 # samples within this radius of a target are neither positives nor negatives
        self.loss_soft_targets : bool = True # landmark -> patch target as bilinear weights over the four nearest patches

        # Learning rate & schedule
        self.coarse_lr : float = 0.0002
        self.coarse_lr_steps : list[int] = [5000]
        self.coarse_lr_decay : float = 0.333333

        self.matcher_lr: float = 0.0002
        self.matcher_lr_steps: list[int] = [5000]
        
        # Other parameters
        self.use_rendered_image : bool = False
        self.augmentation_strength : float = 0.0
        super().__init__(parser, "Exp/Decoder Optimization Params")

class LocalizationParams(ParamGroup):
    def __init__(self, parser):
        # KG extraction params
        self.kg_grad_thr : float = 0.4
        self.kg_surface_depth_thr : float = 0.1
        self.clahe_clip_limit : float = 4.0
        self.max_key_gaussians : int = 5000
        self.kg_opacity_thr : float = 0.3
        self.kg_score_thr : float = 0.1
        self.kg_nms_radius : float = 0.05 # w.r.t. median depth
        self.use_inv_depth : bool = False

        # coarse
        self.coarse_alpha_thr: float = 0.9
        self.coarse_depth_thr = 0.5
        self.coarse_score_thr: float = 0.0
        self.coarse_inlier_thr : float = 12.0
        self.coarse_2d_loc_iterations : int = 3
        
        # coarse localization inference precision for the networks (DINO, 2D decoder, matcher attention).
        # Geometry (depth unprojection, projections, PnP) and the similarity logits always stay fp32.
        self.inference_dtype : str = "fp32" # "fp32" or "fp16"

        # refinement params
        self.mast3r_chk_dir : str = ''

        super().__init__(parser, "Localization Params")
    

    




