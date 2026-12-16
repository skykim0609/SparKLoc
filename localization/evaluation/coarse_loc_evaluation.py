import os
from copy import copy

import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from .loc_eval_metrics import LocEvalDatapack
from .eval_utils import pose_error
from .timing_utils import Profiler, summarize_times, write_timing_entry

from keygaussian_matching.coarse_localization import CoarsePoseEstimator
from scene.scene import Scene
from arguments import EncDecParams, LocalizationParams

from scene.datareader_base import DatareaderBase
from gs_utils.logging_utils import add_summary

def evaluate_coarse_loc_2d3d(scene : Scene, dataset_reader : DatareaderBase, encdec_params : EncDecParams, loc_params : LocalizationParams,
                        output_path : str, render_args_l0 : list, visualize_every : int = 1)->list[LocEvalDatapack]:
    """
    Evaluate coarse pose estimation accuracy over all test cameras.
    Saves a separate LocEvalDatapack for every estimation phase:
      - phase 0 : initial 2D-3D estimate
      - phase j (j >= 1) : j-th 2D-2D refinement iteration

    Visualisation (diagonal split GT vs rendered) is produced only for the
    final phase and saved periodically.

    The latency of every query is measured (see :class:`~.timing_utils.Profiler`; visualisation is
    not timed) and written to ``output_path/timing.json`` under the key ``coarse_loc``, next
    to the datapacks ``coarse_loc_2d3d_eval.json`` and ``coarse_loc_2d2d_<j>_eval.json``. One discarded warm-up query runs first.

    Args:
        scene:            The loaded Scene (with networks already set up).
        encdec_params:    Encoder-decoder configuration.
        loc_params:       Localization hyper-parameters.
        output_path:      Directory where the datapack JSONs and
                          visualisation images will be saved.
        render_args_l0:   Render arguments passed to render_gaussians
                          (e.g. [pipeline_params, bg, *render_args_no_l_post]).
        visualize_every:  Save a visualisation image every N frames
                          (set <= 0 to disable).

    Returns:
        List of LocEvalDatapack, one per estimation phase (length = 1 + coarse_2d_loc_iterations).
    """
    coarse_pose_estimator = CoarsePoseEstimator(scene, encdec_params, loc_params)
    profiler = Profiler(enabled=True)
    coarse_pose_estimator.profiler = profiler
    test_cams = scene.getTestCameras()
    test_cams = sorted(test_cams, key=lambda x: x.image_name)

    dataset_name = dataset_reader.dataset_name
    scene_name = dataset_reader.get_full_scene_name()
    model_name = scene.model_name

    n_phases = 1 + loc_params.coarse_2d_loc_iterations  # phase 0: 2D-3D, phases 1..n: 2D-2D
    datapacks = [LocEvalDatapack(dataset_name, scene_name, model_name) for _ in range(n_phases)]

    os.makedirs(output_path, exist_ok=True)
    vis_dir = os.path.join(output_path, "visualizations")
    if visualize_every > 0:
        os.makedirs(vis_dir, exist_ok=True)

    # Warm-up query (discarded) so lazy CUDA initialisation / autotuning does not inflate the first timing.
    # The estimator changes the camera's resolution in place, hence the copy.
    if len(test_cams) > 0:
        coarse_pose_estimator.estimate_pose(copy(test_cams[0]), render_args_l0)

    times = {"t_2d3d": {}, "t_2d2d": {}, "t_coarse": {}}
    report_every = 5
    pbar = tqdm(total=len(test_cams), desc="Coarse Loc Eval")
    eval_metrics = None
    for i, cam in enumerate(test_cams):
        # Run full pose estimation pipeline (2D-3D + iterative 2D-2D refinement)
        profiler.reset()
        pose_est_results = coarse_pose_estimator.estimate_pose(cam, render_args_l0)
        torch.cuda.synchronize()  # CUDA event timings are only readable once the work has finished
        t_2d3d, t_2d2d = profiler.total_seconds('t1a'), profiler.total_seconds('t1b')
        times["t_2d3d"][cam.image_name] = t_2d3d
        times["t_2d2d"][cam.image_name] = t_2d2d
        times["t_coarse"][cam.image_name] = t_2d3d + t_2d2d

        # ---- Record results for every phase ----
        for j, result in enumerate(pose_est_results):
            dt_j, dR_j = pose_error(result.Tcw_est, cam, deg=True, cm=True)
            n_inliers_j = int(result.inlier_r_idxs.numel())
            datapacks[j].add_result(cam.image_name, result.Tcw_est, n_inliers_j, dR_j, dt_j)

        # Metrics for progress reporting come from the final phase
        result = pose_est_results[-1]
        dt, dR = pose_error(result.Tcw_est, cam, deg=True, cm=True)

        # ---- Periodic visualisation (final phase only) ----
        if visualize_every > 0 and i % visualize_every == 0:
            split_img = coarse_pose_estimator.make_splitted_pose_estimation_image(
                cam, render_args_l0, result.Tcw_est
            )

            fig = plt.figure(figsize=(10, 6))
            plt.title(f"Camera : {cam.image_name}  |  dt={dt:.2f}cm  dR={dR:.3f}°")
            plt.imshow(split_img)
            plt.axis('off')
            fig.tight_layout()

            safe_name = cam.image_name.replace("/", "_").replace("\\", "_")
            fig.savefig(
                os.path.join(vis_dir, f"{safe_name}.png"),
                dpi=150, bbox_inches='tight'
            )
            plt.close(fig)

        if (i + 1) % report_every == 0:
            eval_metrics = datapacks[-1].get_eval_metrics([(5.0, 5.0)])
        postfix = {"cam": cam.image_name, "dt": f"{dt:.2f}cm", "dR": f"{dR:.3f}°",
                   "t_coarse": f"{(t_2d3d + t_2d2d) * 1e3:.1f}ms"}
        if eval_metrics is not None:
            postfix.update({"dt_med": f"{eval_metrics.dt_median:.2f}cm", "dR_med": f"{eval_metrics.dR_median:.3f}°"})
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    # Persist every phase's datapack with its own prefix
    for j, datapack in enumerate(datapacks):
        prefix = "coarse_loc_2d3d" if j == 0 else f"coarse_loc_2d2d_{j}"
        datapack.write(output_path, prefix)

    timing_path = write_timing_entry(output_path, "coarse_loc", {
        "units": "seconds",
        "num_images": len(test_cams),
        "coarse_2d_loc_iterations": loc_params.coarse_2d_loc_iterations,
        "inference_dtype": loc_params.inference_dtype,
        "gpu": torch.cuda.get_device_name(),
        "components": {
            "t_2d3d": "global 2D-3D localization (DINO encoding + 2D-3D matcher + RANSAC PnP)",
            "t_2d2d": "2D-2D refinement summed over coarse_2d_loc_iterations (render + 2D-2D matching + RANSAC PnP)",
            "t_coarse": "t_2d3d + t_2d2d",
        },
        "summary": {name: summarize_times(list(per_image.values())) for name, per_image in times.items()},
        "per_image": {img: {name: times[name][img] for name in times} for img in times["t_coarse"]},
    })
    t_summary = summarize_times(list(times["t_coarse"].values()))
    add_summary(f"Coarse time per query: mean {t_summary['mean'] * 1e3:.1f} ms | median {t_summary['median'] * 1e3:.1f} ms  ({timing_path})")
    return datapacks
