"""Convert the Cambridge Landmarks NVM reconstruction (``reconstruction.nvm``) to a COLMAP model.

Writes ``cameras.txt``, ``images.txt`` and ``points3D.bin``, readable by
:func:`scene.colmap_loader.read_colmap_bin_text`. Every NVM camera becomes its own SIMPLE_RADIAL
COLMAP camera: the NVM focal length, the principal point at the image centre and
``k1 = -k_nvm``. The cameras describe the original (distorted) frames, so
``preprocess_cambridge`` undistorts with them; the readers use only ``f, cx, cy`` of
the processed (undistorted) images afterwards.

The parsing and the conventions (camera centre -> ``tvec = -R C``, ``k1 = -k_nvm``, outlier cameras
with a translation component above 1e4 dropped, ``.jpg`` -> ``.png`` names) follow the STDLoc pipeline
(https://github.com/zju3dv/STDLoc, ``datasets/colmap_from_nvm.py``).

Example:
    python -m dataset_specific.cambridge_landmarks.nvm_to_colmap --scene_dir data/cambridge_landmarks/ShopFacade
"""

import os
import struct
from argparse import ArgumentParser
from typing import List, NamedTuple, Tuple

import numpy as np
import logging
from gs_utils.logging_utils import add_logging_args, setup_logging, add_summary

logger = logging.getLogger(__name__)

__all__ = ["NvmImage", "NvmPoint", "read_nvm", "write_colmap_model", "convert_nvm_to_colmap"]

OUTLIER_TRANSLATION = 1e4  # failed registrations in the Cambridge NVM files have huge translations


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Rotation matrix of a (w, x, y, z) quaternion (normalised first).

    Kept local so the converter only needs NumPy (importing ``scene`` loads the whole model stack).
    """
    w, x, y, z = qvec / np.linalg.norm(qvec)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


class NvmImage(NamedTuple):
    """One NVM camera in COLMAP conventions."""
    image_id: int          # index of the camera in the NVM file
    name: str              # image path relative to the scene folder (.png)
    focal: float           # focal length [px]
    qvec: np.ndarray       # world-to-camera rotation as a (w, x, y, z) quaternion
    tvec: np.ndarray       # world-to-camera translation
    k1: float              # COLMAP SIMPLE_RADIAL coefficient (= -NVM radial distortion)


class NvmPoint(NamedTuple):
    """One NVM 3D point."""
    xyz: np.ndarray
    rgb: np.ndarray
    track: List[Tuple[int, int]]  # (image index, feature index) per observation


def read_nvm(nvm_path: str) -> Tuple[List[NvmImage], List[NvmPoint]]:
    """Parse an NVM_V3 reconstruction.

    Camera lines are ``<name> <focal> <qw qx qy qz> <cx cy cz> <radial distortion> 0`` (camera centre,
    not translation); point lines are ``<x y z> <r g b> <n> (<image idx> <feature idx> <u> <v>) x n``.

    Args:
        nvm_path: Path of ``reconstruction.nvm``.

    Returns:
        ``(images, points)``; cameras with a translation component above ``OUTLIER_TRANSLATION`` are
        dropped (their ids are skipped, the other ids stay the NVM camera indices).
    """
    with open(nvm_path, "r") as f:
        line = f.readline()
        while line.strip() == "" or line.startswith("NVM_V3"):
            line = f.readline()
        num_images = int(line)
        image_rows = []
        while len(image_rows) < num_images:
            line = f.readline()
            if line.strip() == "":
                continue
            image_rows.append(line.split())
        line = f.readline()
        while line.strip() == "":
            line = f.readline()
        num_points = int(line)
        points = []
        while len(points) < num_points:
            line = f.readline()
            if line.strip() == "":
                continue
            data = line.split()
            n_obs = int(data[6])
            track = [(int(data[7 + 4 * j]), int(data[8 + 4 * j])) for j in range(n_obs)]
            points.append(NvmPoint(np.array(data[0:3], dtype=float), np.array(data[3:6], dtype=int), track))

    images = []
    for idx, row in enumerate(image_rows):
        name, focal, qw, qx, qy, qz, cx, cy, cz, k = row[:10]
        qvec = np.array([qw, qx, qy, qz], dtype=float)
        tvec = -_qvec2rotmat(qvec) @ np.array([cx, cy, cz], dtype=float)
        if tvec.max() > OUTLIER_TRANSLATION:
            logger.warning(f"Skipping outlier camera {name} (t = {tvec})")
            continue
        images.append(NvmImage(idx, name.replace(".jpg", ".png"), float(focal), qvec, tvec, -float(k)))
    return images, points


def write_colmap_model(out_dir: str, images: List[NvmImage], points: List[NvmPoint],
                       width: int, height: int) -> None:
    """Write ``cameras.txt``, ``images.txt`` (no 2D points) and ``points3D.bin`` (error 1.0).

    Args:
        out_dir: Output folder (created if missing).
        images: Converted NVM cameras; each gets the COLMAP camera with its own id.
        points: NVM points; their ids are their indices.
        width, height: Size of the original images [px].
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cameras.txt"), "w") as f:
        f.write("# Camera list with one line of data per camera:\n"
                "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                f"# Number of cameras: {len(images)}\n")
        for im in images:
            f.write(f"{im.image_id} SIMPLE_RADIAL {width} {height} "
                    f"{im.focal:.6f} {width / 2:.6f} {height / 2:.6f} {im.k1:.9f}\n")
    with open(os.path.join(out_dir, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n"
                "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                f"# Number of images: {len(images)} , mean observations per image: 0.0\n")
        for im in images:
            vals = " ".join(f"{v:.9f}" for v in (*im.qvec, *im.tvec))
            f.write(f"{im.image_id} {vals} {im.image_id} {im.name}\n\n")
    with open(os.path.join(out_dir, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for pid, pt in enumerate(points):
            f.write(struct.pack("<QdddBBBd", pid, *pt.xyz.tolist(), *pt.rgb.tolist(), 1.0))
            f.write(struct.pack("<Q", len(pt.track)))
            for image_idx, feature_idx in pt.track:
                f.write(struct.pack("<ii", image_idx, feature_idx))


def convert_nvm_to_colmap(scene_dir: str, colmap_folder_name: str = "colmap",
                          width: int = 1920, height: int = 1080) -> str:
    """Convert ``<scene_dir>/reconstruction.nvm`` into ``<scene_dir>/<colmap_folder_name>/``.

    Args:
        scene_dir: Original Cambridge Landmarks scene folder.
        colmap_folder_name: Output folder name inside ``scene_dir``.
        width, height: Size of the original frames (1920x1080 for every Cambridge scene).

    Returns:
        The output COLMAP folder.
    """
    images, points = read_nvm(os.path.join(scene_dir, "reconstruction.nvm"))
    out_dir = os.path.join(scene_dir, colmap_folder_name)
    write_colmap_model(out_dir, images, points, width, height)
    logger.info(f"Converted {scene_dir}/reconstruction.nvm: {len(images)} cameras, {len(points)} points -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert a Cambridge Landmarks NVM reconstruction to a COLMAP model")
    parser.add_argument("--scene_dir", type=str, required=True, help="Scene folder holding reconstruction.nvm")
    parser.add_argument("--colmap_folder_name", type=str, default="colmap")
    add_logging_args(parser)
    args = parser.parse_args()
    setup_logging("nvm_to_colmap", args.log_dir)
    out_dir = convert_nvm_to_colmap(args.scene_dir, args.colmap_folder_name)
    add_summary(f"COLMAP model written to {out_dir}")
