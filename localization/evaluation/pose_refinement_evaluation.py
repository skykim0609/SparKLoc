import torch
from tqdm.auto import tqdm

from localization.evaluation.loc_eval_metrics import LocEvalDatapack
from localization.evaluation.eval_utils import pose_error
from localization.evaluation.timing_utils import Profiler, summarize_times, write_timing_entry
from localization.pose_refinement.refine_pose_mast3r import refine_pose as refine_pose_mast3r
from localization.pose_refinement.refine_pose_dedode import refine_pose as refine_pose_dedode
from localization.pose_refinement.mast3r_utils import *
from fgs_loc_utils.geometry_utils import  DepthUnprojector

from scene.scene import Scene
from arguments import LocalizationParams
from scene.datareader_base import DatareaderBase
from gs_utils.logging_utils import add_summary

def evaluate_pose_refinement(scene : Scene, dataset_reader : DatareaderBase, coarse_loc_data : LocEvalDatapack,
                             refiner_model, loc_params : LocalizationParams, output_path : str,
                            render_args_l0 : list, visualize_every : int = 1,
                            method : str = 'mast3r')->LocEvalDatapack:
    """
    Args:
        refiner_model: For method='mast3r', an AsymmetricMASt3R model (or None to load
            from loc_params.mast3r_chk_dir). For method='dedode', a (extractor, matcher)
            tuple of DeDoDe + LightGlue models.
        method: 'mast3r' or 'dedode', selecting the pose refinement backend.

    The latency of every refinement (render at the coarse pose + matching + RANSAC PnP) is measured
    and written to ``output_path/timing.json`` under the key ``pose_refinement_<method>``, next to
    ``pose_refinement_<method>_eval.json``. One discarded warm-up refinement runs first.
    """
    assert method in ('mast3r', 'dedode'), f"Unknown refinement method: {method}"
    device = scene.device
    unprojector = DepthUnprojector(device)
    profiler = Profiler(enabled=True)
    if method == 'mast3r':
        if refiner_model is None:
            refiner_model = load_mast3r_model_from_dir(loc_params.mast3r_chk_dir, device)
        def run_refine(cam, init_T):
            return refine_pose_mast3r(refiner_model, cam, render_args_l0, init_T,
                                      scene.gaussians, unprojector, loc_params, profiler=profiler)
    else:
        extractor, matcher = refiner_model
        def run_refine(cam, init_T):
            return refine_pose_dedode(extractor, matcher, cam, render_args_l0, init_T,
                                      scene.gaussians, unprojector, loc_params, profiler=profiler)
    test_cams = scene.getTestCameras()
    test_cams = sorted(test_cams, key=lambda x: x.image_name)

    dataset_name = dataset_reader.dataset_name
    scene_name = dataset_reader.get_full_scene_name()
    model_name = scene.model_name
    fine_datapack = LocEvalDatapack(dataset_name, scene_name, model_name)

    # Warm-up refinement (discarded) so lazy CUDA initialisation / autotuning does not inflate the first timing.
    if len(test_cams) > 0:
        run_refine(test_cams[0], coarse_loc_data[test_cams[0].image_name].T_qw_est)

    t_refine = {}
    report_every = 5
    pbar = tqdm(total=len(test_cams), desc=f"Refinement Eval ({method})")
    eval_metrics = None
    for i, cam in enumerate(test_cams):
        init_data = coarse_loc_data[cam.image_name]
        profiler.reset()
        success, Tcw_refined, inliers = run_refine(cam, init_data.T_qw_est)
        torch.cuda.synchronize()  # CUDA event timings are only readable once the work has finished
        t_refine[cam.image_name] = profiler.total_seconds('t2')
        if not success:
            dt, dR = 10000, 180.0
        else:
            dt, dR = pose_error(Tcw_refined, cam, deg=True, cm=True)
        fine_datapack.add_result(cam.image_name, Tcw_refined, len(inliers), dR, dt)
        if (i + 1) % report_every == 0:
            eval_metrics = fine_datapack.get_eval_metrics([(5.0, 5.0)])
        postfix = {"cam": cam.image_name, "dt": f"{dt:.2f}cm", "dR": f"{dR:.3f}°",
                   "t_fine": f"{t_refine[cam.image_name] * 1e3:.1f}ms"}
        if eval_metrics is not None:
            postfix.update({"dt_med": f"{eval_metrics.dt_median:.2f}cm", "dR_med": f"{eval_metrics.dR_median:.3f}°"})
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    prefix = f"pose_refinement_{method}"  # one file per refiner
    fine_datapack.write(output_path, prefix)
    timing_path = write_timing_entry(output_path, prefix, {
        "units": "seconds",
        "num_images": len(test_cams),
        "refiner": method,
        "gpu": torch.cuda.get_device_name(),
        "components": {"t_fine": f"{method} pose refinement (render at the coarse pose + matching + RANSAC PnP)"},
        "summary": {"t_fine": summarize_times(list(t_refine.values()))},
        "per_image": {img: {"t_fine": t} for img, t in t_refine.items()},
    })
    t_summary = summarize_times(list(t_refine.values()))
    add_summary(f"Refinement time per query: mean {t_summary['mean'] * 1e3:.1f} ms | median {t_summary['median'] * 1e3:.1f} ms  ({timing_path})")
    return fine_datapack