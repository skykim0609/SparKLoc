import torch
import numpy as np
from dataclasses import dataclass
import json
import os
import logging

from gs_utils.logging_utils import add_summary

logger = logging.getLogger(__name__)

class LocEvalMetrics:
    def __init__(self, dR_mean: float, dt_mean: float, dR_median: float, dt_median: float):
        self.dR_mean = dR_mean
        self.dt_mean = dt_mean
        self.dR_median = dR_median
        self.dt_median = dt_median
        # Success rate per threshold pair, keyed by (dt_thr [cm], dR_thr [deg]).
        # Dictionary keys in JSON must be strings; they are serialised as "dt|dR".
        self.success_rate: dict[tuple[float, float], float] = {}

    def __repr__(self) -> str:
        rep_str = f"dt_mean : {self.dt_mean:.4f}, dR_mean : {self.dR_mean:.4f}, dt_median : {self.dt_median:.4f}, dR_median : {self.dR_median:.4f}"
        for (dt_thr, dr_thr), ratio in self.success_rate.items():
            rep_str += f", in(dt<{dt_thr:.2f}, dR<{dr_thr:.2f}) : {ratio:.3f}"
        return rep_str

    def add_success_rate(self, dt_thr: float, dR_thr: float, ratio: float):
        self.success_rate[(dt_thr, dR_thr)] = ratio

    def write(self, save_dir: str, prefix: str):
        json_path = os.path.join(save_dir, prefix + ".json")

        # Prepare data for JSON serialization
        # Convert tuple keys (dt, dR) to string "dt|dR"
        serializable_success_rate = {
            f"{k[0]}|{k[1]}": v for k, v in self.success_rate.items()
        }

        output_dict = {
            "dR_mean": self.dR_mean,
            "dt_mean": self.dt_mean,
            "dR_median": self.dR_median,
            "dt_median": self.dt_median,
            "success_rate": serializable_success_rate
        }

        with open(json_path, "w") as f:
            json.dump(output_dict, f, indent=4)

        logger.info(f"Metrics saved to {json_path}")

    @classmethod
    def load(cls, file_path: str):
        """
        Loads a LocEvalMetrics instance from a json file.
        """
        with open(file_path, "r") as f:
            data = json.load(f)

        instance = cls(
            dR_mean=data["dR_mean"],
            dt_mean=data["dt_mean"],
            dR_median=data["dR_median"],
            dt_median=data["dt_median"]
        )

        # Reconstruct tuple keys from strings "dt|dR"
        if "success_rate" in data:
            for key_str, ratio in data["success_rate"].items():
                dt_str, dr_str = key_str.split("|")
                instance.add_success_rate(float(dt_str), float(dr_str), ratio)

        logger.info(f"Metrics successfully loaded from {file_path}")
        return instance


@dataclass
class LocEvalData:
    camera_name: str
    T_qw_est: torch.Tensor
    n_inliers: int
    rot_error: float  # in deg
    trans_error: float  # In cm

    def __repr__(self) -> str:
        rep_str = f"camera_name : {self.camera_name}"
        rep_str += f"T_qw_est \n: {self.T_qw_est}\n"
        rep_str += f"dt : {self.trans_error:.4f}(cm), dR : {self.rot_error:.4f}(deg)\n"
        return rep_str

    def to_dict(self):
        """Helper to convert instance to JSON-friendly dict"""
        return {
            "camera_name": self.camera_name,
            "T_qw_est": self.T_qw_est.cpu().tolist(),  # Tensor to list
            "n_inliers": self.n_inliers,
            "rot_error": self.rot_error,
            "trans_error": self.trans_error
        }

    @staticmethod
    def from_dict(data):
        """Helper to create instance from dict"""
        return LocEvalData(
            camera_name=data["camera_name"],
            T_qw_est=torch.tensor(data["T_qw_est"]),  # List to Tensor
            n_inliers=data.get("n_inliers", 0),
            rot_error=data["rot_error"],
            trans_error=data["trans_error"]
        )


class LocEvalDatapack:
    def __init__(self, dataset_name: str, scene_name: str, model_name: str):
        self.dataset_name = dataset_name
        self.scene_name = scene_name
        self.model_name = model_name
        self.data: dict[str, LocEvalData] = {}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.data[key]
        # Integer or slice — operate on the ordered list of (cam_name, LocEvalData) pairs
        items = list(self.data.items())
        selected = items[key]               # works for both int and slice
        if isinstance(key, int):
            return selected[1]              # return the single LocEvalData
        # slice → return a new LocEvalDatapack containing the selected entries
        sliced = LocEvalDatapack(self.dataset_name, self.scene_name, self.model_name)
        sliced.data = {cam_name: data for cam_name, data in selected}
        return sliced

    def add_result(self, cam_name: str, T_qw_est: torch.Tensor, n_inliers: int, rot_error: float, trans_error: float):
        assert type(n_inliers) is int
        self.data[cam_name] = LocEvalData(cam_name, T_qw_est, n_inliers, rot_error, trans_error)

    def write(self, save_dir: str, prefix: str):
        json_file_path = os.path.join(save_dir, f"{prefix}_eval.json")

        # Construct a dictionary for the entire datapack
        output_data = {
            "dataset_name": self.dataset_name,
            "scene_name": self.scene_name,
            "model_name": self.model_name,
            # Convert each LocEvalData object to a dictionary
            "results": {cam_name: data_obj.to_dict() for cam_name, data_obj in self.data.items()}
        }

        with open(json_file_path, "w") as f:
            json.dump(output_data, f, indent=4)

        logger.info(f"Evaluation results saved to {json_file_path}")

    @classmethod
    def load(cls, dataset_name: str, scene_name: str, file_path: str):
        """
        Loads the data from a json file and reconstructs the LocEvalDatapack instance.
        """
        basename = os.path.basename(file_path)
        # Assuming filename format is {prefix}_{model_name}_eval.json
        parts = basename.replace("_eval.json", "").split("_")

        # The model name is everything after the first underscore
        if len(parts) >= 2:
            model_name = "_".join(parts[1:])
        else:
            model_name = "unknown"

        instance = cls(dataset_name, scene_name, model_name)

        with open(file_path, "r") as f:
            loaded_json = json.load(f)

            # Metadata stored in the JSON takes precedence
            if "model_name" in loaded_json:
                instance.model_name = loaded_json["model_name"]

            results = loaded_json.get("results", {})
            for cam_name, data_dict in results.items():
                # reconstruct LocEvalData and put back into dictionary
                instance.data[cam_name] = LocEvalData.from_dict(data_dict)

        return instance

    def get_eval_metrics(self, thresholds: list[tuple[float, float]]) -> LocEvalMetrics:
        """Median / mean errors and the success rate at each threshold pair.

        Args:
            thresholds: ``(dt_thr [cm], dR_thr [deg])`` pairs; a query succeeds at a pair when
                both its translation and rotation errors are below the thresholds.
        """
        if not self.data:
            return LocEvalMetrics(0.0, 0.0, 0.0, 0.0)

        drs = np.array([data.rot_error for data in self.data.values()])
        dts = np.array([data.trans_error for data in self.data.values()])

        # Avoid empty slice warnings/errors
        valid_drs = drs[drs < 1e9]
        valid_dts = dts[dts < 1e9]

        dr_mean = float(np.mean(valid_drs)) if len(valid_drs) > 0 else 0.0
        dt_mean = float(np.mean(valid_dts)) if len(valid_dts) > 0 else 0.0
        dr_median = float(np.median(drs)) if len(drs) > 0 else 0.0
        dt_median = float(np.median(dts)) if len(dts) > 0 else 0.0

        metrics = LocEvalMetrics(dr_mean, dt_mean, dr_median, dt_median)

        for dt_thr, dr_thr in thresholds:
            dr_mask = drs < dr_thr
            dt_mask = dts < dt_thr
            success = int(np.logical_and(dr_mask, dt_mask).sum())
            metrics.add_success_rate(dt_thr, dr_thr, success / len(self.data))
        return metrics

def summarize_datapack(datapack: LocEvalDatapack,
                       thresholds: list[tuple[float, float]]) -> dict:
    """Compute recall at ``thresholds`` and median errors for a datapack.

    Args:
        datapack: Evaluated poses for a single scene.
        thresholds: ``(dt_thr [cm], dR_thr [deg])`` pairs.

    Returns:
        Dict with ``recalls`` (a ``{(dt_thr, dR_thr): ratio}`` mapping),
        ``dR_median`` (deg) and ``dt_median`` (cm).
    """
    metrics = datapack.get_eval_metrics(thresholds)
    return {
        "recalls": metrics.success_rate,
        "dR_median": metrics.dR_median,
        "dt_median": metrics.dt_median,
    }

def format_recall_str(recalls: dict, unit: str = "cm") -> str:
    """One-line ``Recall < (dt, dR) : ratio`` string over arbitrary thresholds.

    Args:
        recalls: ``{(dt_thr, dR_thr [deg]): ratio}`` mapping (e.g. the ``recalls``
            entry of :func:`summarize_datapack`).
        unit: Label for the translation threshold. Defaults to ``"cm"``, but scale-free
            reconstructions (MegaDepth, BlendedMVG, any COLMAP scene) carry no metric
            scale and should pass ``"ru"`` — printing "cm" there states a physical
            distance the number does not have.
    """
    return "   |   ".join(
        f"Recall < ({dt:.1f}{unit}, {dR:.1f}deg) : {val:.4f}"
        for (dt, dR), val in recalls.items()
    )

def print_localization_result(scene_name: str,
                             thresholds : list[tuple[float, float]],
                             datapacks : dict[str, LocEvalDatapack]):
    """Add a per-scene result block to the run summary: one line per datapack (threshold-adaptive).

    Shared by the dataset-specific evaluation drivers (7-Scenes / Cambridge).

    Args:
        scene_name: Scene identifier.
        thresholds: ``(dt_thr [cm], dR_thr [deg])`` pairs.
        datapacks: ``{tag: datapack}``, e.g. the coarse phases or ``{"coarse": ..., "fine": ...}``;
            one line is added per entry, in insertion order.
    """
    lines = [f"----- {scene_name} -----"]
    for tag, datapack in datapacks.items():
        stats = summarize_datapack(datapack, thresholds)
        lines.append(f"[{tag:>6}] median : {stats['dt_median']:.3f} cm, {stats['dR_median']:.3f} deg   "
                     f"| {format_recall_str(stats['recalls'])}")
    add_summary("\n".join(lines))