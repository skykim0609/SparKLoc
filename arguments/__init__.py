#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
from .param_group import ParamGroup, GroupParams, json_to_namespace, namespace_to_json
from .experiment_params import DatasetParams, EncDecParams, LocalizationParams, MatcherOptParams
import json

class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree :int = 3
        self._model_path :str = ""
        self.model_postfix : str= ""
        self.localizer_name : str = "match_2d3d_default"
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.dim_l_app = 16
        self.act_hidden_dim = 64
        self.use_sh_coeffs = False
        super().__init__(parser, "Loading Parameters", sentinel)

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = True
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.c_base_lr = 0.0025
        self.sh_coeffs_lr = 0.0005
################################################
        self.app_lr_init = 0.01
        self.app_lr_final = 0.001
        self.app_lr_delay_steps = 0
        self.app_lr_delay_mult = 0.0
#################################################
        self.act_decode_lr = 0.01
        self.act_decode_lr_steps = [5000, 15000, 25000]
#################################################
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.opacity_reset_until = 15000
        self.densify_grad_threshold = 0.0002
        # Pruning thresholds (see training/train_gaussians.py)
        self.opacity_cull = 0.005
        self.influence_cull = 0.01
        super().__init__(parser, "Optimization Parameters")

def get_args_from_json(parser: ArgumentParser, config_path : str)->Namespace:
    """Load all available arguments from a config JSON into a nested Namespace.

    The config is expected to follow the layout of the files in ``configs/``:
    top-level keys (``model_params``, ``dataset_params``, ``pipeline_params``,
    ``optimization_params``, ``field_params``, ``localization_params``) each map to a dict
    of parameter name/value pairs.

    Each known group is instantiated on ``parser`` (registering all of its
    arguments) and then ``extract``-ed against the JSON values, so the returned
    object mirrors the ``json_to_namespace`` + per-group ``.extract()`` pattern:
    a ``Namespace`` whose attributes are the group names, each holding a
    ``GroupParams`` with defaults filled in and JSON values applied. Top-level
    keys not matching a known group are passed through unchanged.

    **Every** known group is always present on the result. A group the config file
    omits (e.g. ``field_params`` in a Gaussian-training-only config) comes back
    fully populated with its ``ParamGroup`` defaults rather than being absent, so
    callers never have to guard attribute access with ``hasattr``/``getattr``.

    Args:
        parser: An ``ArgumentParser`` on which the ``ParamGroup`` subclasses are
            registered (the parser is mutated in place).
        config_path: Path to a config JSON file.

    Returns:
        An ``argparse.Namespace`` with one ``GroupParams`` per known group, plus any
        unrecognised top-level keys passed through unchanged.
    """
    # Map each config top-level key to its ParamGroup class.
    group_classes = {
        "model_params": ModelParams,
        "pipeline_params": PipelineParams,
        "optimization_params": OptimizationParams,
        "dataset_params": DatasetParams,
        "enc_dec_params" : EncDecParams,
        "matcher_opt_params": MatcherOptParams,
        "localization_params": LocalizationParams,
    }

    with open(config_path, "r") as cfg_file:
        json_data = json.load(cfg_file)
    params = json_to_namespace(json_data)

    # Instantiate every group on the parser so all arguments are registered,
    # then extract each group (defaults filled, JSON values applied).
    groups = {key: cls(parser) for key, cls in group_classes.items()}

    result = Namespace()
    # Iterate the group table, not the file: a section the config omits still yields
    # that group's defaults instead of disappearing from the result.
    for group_key, group in groups.items():
        extracted = group.extract(getattr(params, group_key, Namespace()))
        # ParamGroup stores CLI-shorthand options with a leading underscore
        # (``_model_path``), and ``extract`` only strips it for keys the input
        # actually supplied. Expose the public name for any that fell back to a
        # default, so a defaulted group is usable the same way a populated one is.
        for name, value in list(vars(extracted).items()):
            if name.startswith("_") and name[1:] not in vars(extracted):
                setattr(extracted, name[1:], value)
        setattr(result, group_key, extracted)

    # Pass through any top-level key without a matching group.
    for group_key, group_value in vars(params).items():
        if group_key not in groups:
            setattr(result, group_key, group_value)
    return result