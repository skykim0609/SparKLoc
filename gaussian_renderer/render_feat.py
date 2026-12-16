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

import torch
from scene.gaussian_model import GaussianModel

from diff_gauss import GaussianRasterizer, GaussianRasterizationSettings

def render_gaussians(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
                        scaling_modifier: float = 1.0, use_l_app: bool = True) -> dict:
    """Rasterize the Gaussians of ``pc`` from ``viewpoint_camera`` with diff_gauss.

    Args:
        viewpoint_camera: Camera with intrinsics (Fx, Fy, Cx, Cy) and view / projection matrices.
        pc: The Gaussian model.
        pipe: Pipeline parameters (``compute_cov3D_python``, ``debug``, ``antialiasing``).
        bg_color: ``(3,)`` background colour.
        scaling_modifier: Scale multiplier of every Gaussian.
        use_l_app: Apply the per-image appearance embedding to the colours.

    Returns:
        Dict with ``render`` (3, H, W), ``depth`` and ``alpha`` (1, H, W; depth is alpha-weighted),
        ``viewspace_points`` (screen-space means, for densification gradients), ``visibility_filter``
        and ``radii`` (N,), and ``max_influence`` (N,) for influence-based pruning.
    """
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device=torch.device('cuda')) + 0
    try:
        screenspace_points.retain_grad()
    except RuntimeError:  # no grad mode
        pass
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        Fx=viewpoint_camera.Fx, Fy=viewpoint_camera.Fy, Cx=viewpoint_camera.Cx, Cy=viewpoint_camera.Cy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=0,  # colours are precomputed (compute_color)
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    # Either a precomputed 3D covariance or scale / rotation, from which the rasterizer computes it.
    scales = None
    rotations = None
    cov3Ds_precomp = None
    if pipe.compute_cov3D_python:
        cov3Ds_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    rendered_color, rendered_depth, _, rendered_alpha, radii, _, max_influence = rasterizer(
        means3D=pc.get_xyz,
        means2D=screenspace_points,
        opacities=pc.get_opacity,
        shs=None,
        colors_precomp=pc.compute_color(viewpoint_camera, use_l_app),
        scales=scales,
        rotations=rotations,
        cov3Ds_precomp=cov3Ds_precomp,
        extra_attrs=None)
    return {"render": rendered_color,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
            "depth": rendered_depth,
            "alpha": rendered_alpha,
            "max_influence": max_influence}

# Trailing render_gaussians arguments: (scaling_modifier, use_l_app)
render_args_l_app_post = [1.0, True]
render_args_no_l_post = [1.0, False]
