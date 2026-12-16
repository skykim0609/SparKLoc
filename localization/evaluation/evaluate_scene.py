"""Per-scene evaluation wrappers shared by the dataset-specific drivers.

A driver parses its config, loads the frozen DINO backbone (and, for refinement, the refiner
model) once and then calls one of the ``evaluate_scene_*`` functions per scene, which loads the
3DGS scene with its test cameras, locates or (re)computes the coarse results, runs the evaluation,
prints the summary and releases the scene.
"""
import gc
import os
from typing import Any

import torch

from arguments import (ModelParams, OptimizationParams, PipelineParams, EncDecParams,
                       MatcherOptParams, LocalizationParams)
from gaussian_renderer import render_args_no_l_post
from scene.datareader_base import DatareaderBase
from scene.scene import Scene

from .coarse_loc_evaluation import evaluate_coarse_loc_2d3d
from .loc_eval_metrics import LocEvalDatapack, print_localization_result
from .pose_refinement_evaluation import evaluate_pose_refinement
import logging

logger = logging.getLogger(__name__)


def find_coarse_datapack(coarse_output_dir: str, loc_params: LocalizationParams,
                         dataset_name: str, scene_name: str) -> LocEvalDatapack | None:
    """Load the best available coarse localization datapack of a scene.

    Searches ``coarse_output_dir`` for the final 2D-2D phase first, then the earlier 2D-2D phases,
    then the initial 2D-3D phase.

    Returns:
        The first datapack found, or None when the directory holds no coarse result.
    """
    n_iter = loc_params.coarse_2d_loc_iterations

    # Build candidate file names from best to worst phase
    candidates = []
    for j in range(n_iter, 0, -1):
        candidates.append(f"coarse_loc_2d2d_{j}_eval.json")
    candidates.append("coarse_loc_2d3d_eval.json")

    for fname in candidates:
        fpath = os.path.join(coarse_output_dir, fname)
        if os.path.exists(fpath):
            logger.info(f"  Loading coarse datapack from: {fpath}")
            return LocEvalDatapack.load(dataset_name, scene_name, fpath)

    logger.warning(f"No coarse localization datapack found in: {coarse_output_dir}")
    return None


def scene_output_dir(output_root: str, dataset_reader: DatareaderBase, localizer_name: str) -> str:
    """``output_root / dataset_name / full_scene_name / localizer_name``: the layout every driver writes to."""
    return os.path.join(output_root, dataset_reader.dataset_name,
                        dataset_reader.get_full_scene_name(), localizer_name)


def coarse_phase_tags(datapacks: list[LocEvalDatapack]) -> dict[str, LocEvalDatapack]:
    """Label the per-phase datapacks of :func:`evaluate_coarse_loc_2d3d` as ``2D-3D``, ``2D-2D j``."""
    return {("2D-3D" if j == 0 else f"2D-2D {j}"): datapack for j, datapack in enumerate(datapacks)}


def load_test_scene(dataset_reader: DatareaderBase, model_params: ModelParams, opt_params: OptimizationParams,
                    pipeline_params: PipelineParams, device: torch.device,
                    load_iteration: int = -1) -> tuple[Scene, ModelParams, list]:
    """Load a trained 3DGS scene with its test cameras only.

    Returns:
        ``(scene, model_params, render_args_l0)`` where ``model_params`` are the ones the scene
        was saved with and ``render_args_l0`` the render arguments for the level-0 rasterizer.
    """
    scene = Scene(model_params, dataset_reader, opt_params, device=device,
                    load_iteration=load_iteration, load_only='test')
    model_params, _, _ = scene.get_params()
    bg = torch.ones(3, device=device) if model_params.white_background else torch.zeros(3, device=device)
    render_args_l0 = [pipeline_params, bg, *render_args_no_l_post]
    return scene, model_params, render_args_l0


def _run_coarse_localization(scene: Scene, dataset_reader: DatareaderBase, model_params: ModelParams,
                             encdec_params: EncDecParams, matcher_opt_params: MatcherOptParams,
                             loc_params: LocalizationParams, dino_model: Any, render_args_l0: list,
                             output_dir: str, thresholds: list[tuple[float, float]], network_iteration: int,
                             visualize_every: int) -> list[LocEvalDatapack]:
    """Set up the localization networks, run coarse localization and print the per-phase summary."""
    scene.setup_networks(model_params.localizer_name, encdec_params, matcher_opt_params,
                         dino_model, network_iteration, load_existing_conf=True)
    datapacks = evaluate_coarse_loc_2d3d(scene, dataset_reader, encdec_params, loc_params,
                                         output_dir, render_args_l0,
                                         visualize_every=visualize_every)
    print_localization_result(dataset_reader.get_full_scene_name(), thresholds, coarse_phase_tags(datapacks))
    logger.info(f"  Coarse results saved to {output_dir}")
    return datapacks


def evaluate_scene_coarse(dataset_reader: DatareaderBase, model_params: ModelParams, opt_params: OptimizationParams,
                          pipeline_params: PipelineParams, encdec_params: EncDecParams,
                          matcher_opt_params: MatcherOptParams, loc_params: LocalizationParams,
                          dino_model: Any, device: torch.device, output_root: str,
                          thresholds: list[tuple[float, float]], load_iteration: int = -1,
                          network_iteration: int = -1,
                          visualize_every: int = 10) -> list[LocEvalDatapack]:
    """Coarse (2D-3D, then 2D-2D) localization of one scene's test cameras.

    Args:
        dataset_reader: Reader already pointed at the scene to evaluate.
        model_params, opt_params, pipeline_params: 3DGS model / rasterizer parameters from the config.
        encdec_params, matcher_opt_params, loc_params: Localization network and inference parameters.
        dino_model: Frozen DINO backbone.
        device: CUDA device the scene and networks are loaded on.
        output_root: Datapacks and visualisations go to ``output_root/dataset/scene/localizer``.
        thresholds: ``(dt_thr [cm], dR_thr [deg])`` pairs for the printed recalls.
        load_iteration: 3DGS checkpoint iteration (-1 = latest).
        network_iteration: Localization network checkpoint iteration (-1 = latest).
        visualize_every: Save a visualisation every N queries (<= 0 disables).

    Returns:
        One datapack per phase: phase 0 is the 2D-3D estimate, phase j the j-th 2D-2D iteration.
    """
    scene, model_params, render_args_l0 = load_test_scene(dataset_reader, model_params, opt_params,
                                                          pipeline_params, device, load_iteration)
    output_dir = scene_output_dir(output_root, dataset_reader, model_params.localizer_name)
    datapacks = _run_coarse_localization(scene, dataset_reader, model_params, encdec_params, matcher_opt_params,
                                         loc_params, dino_model, render_args_l0, output_dir, thresholds,
                                         network_iteration, visualize_every)
    # Release the scene (Gaussians, networks, field) before the next scene is loaded.
    del scene
    gc.collect()
    torch.cuda.empty_cache()
    return datapacks


def evaluate_scene_full(dataset_reader: DatareaderBase, model_params: ModelParams,
                        opt_params: OptimizationParams, pipeline_params: PipelineParams,
                        encdec_params: EncDecParams, matcher_opt_params: MatcherOptParams,
                        loc_params: LocalizationParams, dino_model: Any, refiner_model: Any,
                        refiner_method: str, device: torch.device, coarse_output_root: str,
                        output_root: str, thresholds: list[tuple[float, float]],
                        load_iteration: int = -1, network_iteration: int = -1,
                        visualize_every: int = 10) -> tuple[LocEvalDatapack, LocEvalDatapack]:
    """Refine one scene's coarse poses with MASt3R / DeDoDe and evaluate the result.

    The coarse poses are read from ``coarse_output_root/dataset/scene/localizer`` (latest 2D-2D
    phase first, see :func:`find_coarse_datapack`). When nothing is saved there, coarse
    localization is run and saved there first and refinement starts from its last phase.

    Args:
        refiner_model: MASt3R model, or the ``(extractor, matcher)`` pair for DeDoDe.
        refiner_method: 'mast3r' or 'dedode'.
        coarse_output_root: Root of the saved coarse localization results.
        output_root: Refined datapacks go to ``output_root/dataset/scene/localizer``.
        (The remaining arguments are as in :func:`evaluate_scene_coarse`.)

    Returns:
        ``(coarse_datapack, fine_datapack)``: the poses refinement started from and the refined ones.
    """
    scene, model_params, render_args_l0 = load_test_scene(dataset_reader, model_params, opt_params,
                                                          pipeline_params, device, load_iteration)
    full_scene_name = dataset_reader.get_full_scene_name()

    coarse_dir = scene_output_dir(coarse_output_root, dataset_reader, model_params.localizer_name)
    coarse_datapack = find_coarse_datapack(coarse_dir, loc_params, dataset_reader.dataset_name, full_scene_name)
    if coarse_datapack is None:
        logger.info(f"  Running coarse localization for scene '{full_scene_name}' first.")
        coarse_datapacks = _run_coarse_localization(scene, dataset_reader, model_params, encdec_params,
                                                    matcher_opt_params, loc_params, dino_model, render_args_l0,
                                                    coarse_dir, thresholds, network_iteration, visualize_every)
        # Refinement starts from the last coarse phase (the final 2D-2D iteration).
        coarse_datapack = coarse_datapacks[-1]

    output_dir = scene_output_dir(output_root, dataset_reader, model_params.localizer_name)
    os.makedirs(output_dir, exist_ok=True)
    fine_datapack = evaluate_pose_refinement(scene, dataset_reader, coarse_datapack, refiner_model, loc_params,
                                             output_dir, render_args_l0,
                                             visualize_every=visualize_every, method=refiner_method)

    print_localization_result(full_scene_name, thresholds, {"coarse": coarse_datapack, "fine": fine_datapack})
    logger.info(f"  Refined results saved to {output_dir}")
    # Release the scene (Gaussians, networks, field) before the next scene is loaded.
    del scene
    gc.collect()
    torch.cuda.empty_cache()
    return coarse_datapack, fine_datapack
