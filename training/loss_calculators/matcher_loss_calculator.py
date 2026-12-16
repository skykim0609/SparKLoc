import torch
import torch.nn.functional as F
from torchvision.transforms import Compose as TT

from scene import Scene
from arguments import PipelineParams, EncDecParams, MatcherOptParams, LocalizationParams
from scene.cameras import Camera

from fgs_loc_utils.gaussian_utils import project_points, evaluate_depth_error
from fgs_loc_utils.geometry_utils import evaluate_in_frustum_points
from gs_utils.graphics_utils import make_uv_patches

from .matcher_train_utils import *
from .loss_calculator import LossCalculator

class MatcherLossCalculator(LossCalculator):
    def __init__(self, scene : Scene, pipeline_params : PipelineParams, encdec_params : EncDecParams, matcher_opt_params : MatcherOptParams, loc_params : LocalizationParams):
        super(MatcherLossCalculator, self).__init__(scene, pipeline_params, dropout_l_app = 0.0)
        self.encdec_params = encdec_params
        self.matcher_opt_params = matcher_opt_params
        self.loc_params = loc_params
        self.attn_matcher = scene.attn_matcher_optimizer.network
        self.coarse_2d_decoder = scene.coarse_2d_optimizer.network
        self.sparse_3d_feature_field = scene.sparse_3d_optimizer.network
        self.dino_collector = scene.dino_feature_collector
        self.key_gs_idxs = self.sparse_3d_feature_field.key_gs_idxs
        self.X3d_key = self.gaussians.get_xyz[self.key_gs_idxs].detach()  # we won't compute gradients back to 3D points
        s = matcher_opt_params.augmentation_strength
        self.augmentation = build_appearance_augmentations(s) if s > 0.0  else None

    @torch.no_grad()
    def prepare_pseudo_ground_truths(self, cam : Camera, depth_map : torch.Tensor):
        ds = self.encdec_params.downsample_rate
        device = self.gaussians.device
        uvs_2d = make_uv_patches(cam.image_height, cam.image_width, u_rate=ds).to(device)
        uvs, zs = project_points(self.X3d_key, cam)
        def _get_matches_and_vis_scores(key_idxs : torch.Tensor, vis_scores : torch.Tensor):
            """
            key_idxs : (N_in_valid/all, ) shaped tensor, for valid key_gs_idxs from mask
            vis_scores : (N_k, ) shaped tensor, visibility scores for all Gaussians
            """
            vis_scores_this = vis_scores[key_idxs]
            uvs_this = uvs[key_idxs]
            
            vis_scores_new = torch.zeros_like(vis_scores) # (N_k,)
            vis_scores_new[key_idxs] = vis_scores_this

            visible_mask = vis_scores_this > 1e-5 # (N_in_valid/all,)
            uvs_surf = uvs_this[visible_mask] # (N_in -> N_vis, 2)
            key_idxs_surf = key_idxs[visible_mask]

            if visible_mask.sum() == 0:
                empty_long = torch.empty(0, dtype=torch.long, device=device)
                return empty_long, empty_long, vis_scores_new
            
            n_patch_u = (cam.image_width + ds - 1) // ds

            pu = torch.clamp((uvs_surf[:, 0] / ds).long(), min=0, max=n_patch_u - 1)
            pv = torch.clamp((uvs_surf[:, 1] / ds).long(), min=0, max=(cam.image_height + ds - 1) // ds - 1)
            patch_idx = pv * n_patch_u + pu  # index in flattened uvs_2d  (N_vis)

            patch_centers = uvs_2d[patch_idx]
            d2 = torch.sum((uvs_surf - patch_centers) ** 2, dim=-1)

            # Resolve many-to-one assignments (same patch) by nearest-to-center.
            best_for_patch = {}
            for i in range(patch_idx.shape[0]): # For each key-Gaussian projected in the image (N_vis)
                p_idx = int(patch_idx[i].item())
                curr_d2 = float(d2[i].item())
                if p_idx not in best_for_patch:
                    best_for_patch[p_idx] = (curr_d2, i)
                elif curr_d2 < best_for_patch[p_idx][0]:
                    best_for_patch[p_idx] = (curr_d2, i)

            keep_rows = torch.tensor([v[1] for v in best_for_patch.values()], dtype=torch.long, device=device)
            match_2d_idxs = patch_idx[keep_rows].long()
            match_3d_idxs = key_idxs_surf[keep_rows].long() 
            return match_2d_idxs, match_3d_idxs, vis_scores_new
        
        use_rendered_image = self.matcher_opt_params.use_rendered_image
        vis_scores, key_idx_in_all, key_idx_in_valid = self.compute_visibility_score(cam, uvs, zs, depth_map)
        
        # For GT Image : key_idx_in_all
        match_2d_idxs_a, match_3d_idxs_a, vis_scores_a = _get_matches_and_vis_scores(key_idx_in_all, vis_scores)
        if not use_rendered_image:
            return [match_2d_idxs_a], [match_3d_idxs_a], vis_scores_a.unsqueeze(0)
        if key_idx_in_all.numel() != key_idx_in_valid.numel():
            match_2d_idxs_v, match_3d_idxs_v, vis_scores_v = _get_matches_and_vis_scores(key_idx_in_valid, vis_scores)
        else:
            match_2d_idxs_v, match_3d_idxs_v, vis_scores_v = match_2d_idxs_a, match_3d_idxs_a, vis_scores_a
        match_2d_idxs = [match_2d_idxs_a, match_2d_idxs_v]
        match_3d_idxs = [match_3d_idxs_a, match_3d_idxs_v]
        vis_scores = torch.stack([vis_scores_a, vis_scores_v], dim=0)
        return match_2d_idxs, match_3d_idxs, vis_scores

    @torch.no_grad()
    def prepare_dense_pseudo_ground_truths(self, cam : Camera, depth_map : torch.Tensor):
        """Pseudo ground truth for the dense matching loss: every visible landmark with its projection.

        Same visibility test as :meth:`prepare_pseudo_ground_truths` (in frustum, on the rendered
        surface, inside the mask), but landmarks sharing a patch are all kept; the loss resolves them.

        Returns:
            One ``(vis_idxs (K,), uv_vis (K, 2))`` tuple per batch item, in the same batch order as
            :meth:`prepare_pseudo_ground_truths` (the second item is only present when the rendered
            image is used for training).
        """
        uvs, zs = project_points(self.X3d_key, cam)
        use_rendered_image = self.matcher_opt_params.use_rendered_image
        vis_scores, key_idx_in_all, key_idx_in_valid = self.compute_visibility_score(cam, uvs, zs, depth_map)

        def _visible(key_idxs : torch.Tensor):
            on_surface = key_idxs[vis_scores[key_idxs] > 1e-5]
            return on_surface, uvs[on_surface]

        targets = [_visible(key_idx_in_all)]
        if use_rendered_image:
            targets.append(_visible(key_idx_in_valid) if key_idx_in_all.numel() != key_idx_in_valid.numel() else targets[0])
        return targets

    def compute_visibility_score(self, cam : Camera, uvs : torch.Tensor, zs : torch.Tensor, depth_map : torch.Tensor):
        """
        uvs : All key-Gaussian projected UVs in the image
        zs : All key-Gaussian depths in the image
        depth_map : (H, W) Depth map of the image
        """
        H, W = cam.image_height, cam.image_width
        if cam.has_mask():
            mask = cam.mask.to(uvs.device)
            if len(mask.shape) >= 3:
                all_mask = torch.all(mask, dim=0)
                valid_mask = all_mask
            else:
                valid_mask = all_mask = mask
        else:
            valid_mask = all_mask = torch.ones((H, W), dtype=bool, device=uvs.device)
        vis_scores = torch.zeros((uvs.shape[0],), device=uvs.device, dtype=uvs.dtype)
        in_frustum_mask = evaluate_in_frustum_points(uvs, zs, cam.image_height, cam.image_width)
        if in_frustum_mask.sum() == 0:
            return torch.zeros((uvs.shape[0],), device=uvs.device, dtype=uvs.dtype), torch.empty(0, dtype=torch.long, device=uvs.device), torch.empty(0, dtype=torch.long, device=uvs.device)
        uvs_in = uvs[in_frustum_mask]
        zs_in = zs[in_frustum_mask]

        u_norm = (uvs_in[:, 0] / (W - 1)) * 2 - 1
        v_norm = (uvs_in[:, 1] / (H - 1)) * 2 - 1
        grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(1) # (1, 1, N_vis, 2)
        depth_diff = evaluate_depth_error(depth_map, zs_in, self.sparse_3d_feature_field.med_depth, grid, use_inv_depth = self.loc_params.use_inv_depth)
        kg_surface_depth_thr = self.loc_params.kg_surface_depth_thr * 2.0
        s_d = F.relu(1.0 - torch.pow(depth_diff / kg_surface_depth_thr, 2))
        if not all_mask.all():
            sampled_all_mask = F.grid_sample(all_mask.unsqueeze(0).unsqueeze(0).float(), grid, mode='nearest', padding_mode='zeros', align_corners=True).view(-1) > 0.5
        else: 
            sampled_all_mask = torch.ones_like(depth_diff, dtype=bool, device=uvs.device)
        vis_scores[in_frustum_mask] = s_d
        key_idx_in = torch.nonzero(in_frustum_mask).flatten() # (N_in,)
        key_idx_in_all = key_idx_in[torch.nonzero(sampled_all_mask).flatten()] # (N_in_all,)
        assert valid_mask.shape == all_mask.shape
        if torch.logical_xor(valid_mask, all_mask).sum() > 0:
            sampled_valid_mask = F.grid_sample(valid_mask.unsqueeze(0).unsqueeze(0).float(), grid, mode='nearest', padding_mode='zeros', align_corners=True).view(-1) > 0.5
            key_idx_in_valid = key_idx_in[torch.nonzero(sampled_valid_mask).flatten()] # (N_in_valid,)
        else:
            key_idx_in_valid = key_idx_in_all
        return vis_scores, key_idx_in_all, key_idx_in_valid

    def compute_matcher_loss_functions(self, iteration : int, cam: Camera, input_transform : TT):
        ind_values = {}
        total_loss = 0.0
        # Resize the camera to the encoder's default input width and Height for the input image
        if cam.image_width != self.encdec_params.W_default:
            ratio = self.encdec_params.W_default / cam.image_width
            cam.modify_resolution(ratio)
        gt_image, sky_mask, valid_mask, render_pkg = self.prepare_values(cam, use_l_app = False)
        img_l0 = render_pkg["render"]
        alpha = F.softplus(render_pkg['alpha'].squeeze().detach(), beta = 20.0)
        depth = render_pkg['depth'].squeeze().detach()
        depth_map = (depth / alpha).squeeze()

        use_rendered_image = self.matcher_opt_params.use_rendered_image

        matching_loss_type = self.matcher_opt_params.matching_loss
        assert matching_loss_type in ("dense", "sparse"), f"Unknown matching_loss: {matching_loss_type}"

        # Dino Feature evaluation
        with torch.no_grad():
            if matching_loss_type == "dense":
                dense_targets = self.prepare_dense_pseudo_ground_truths(cam, depth_map)
                has_targets = any(t[0].numel() > 0 for t in dense_targets)
            else:
                match_2d_idxs_list, match_3d_idxs_list, _ = self.prepare_pseudo_ground_truths(cam, depth_map) # (K,)
                has_targets = any(m.numel() > 0 for m in match_2d_idxs_list)
            H, W = gt_image.shape[-2:]
            if use_rendered_image:
                imgs_tf = input_transform(torch.stack((img_l0, gt_image), dim=0))
            else:
                imgs_tf = input_transform(gt_image.unsqueeze(0))
            feats = self.dino_collector.forward(imgs_tf) # one map per fused DINO layer, shallow to deep

        # 2D feature prediction
        Hout, Wout = H // self.encdec_params.downsample_rate, W // self.encdec_params.downsample_rate
        F_2d = self.coarse_2d_decoder.forward(feats, (Hout, Wout), 'bnd')

        F_3d = self.sparse_3d_feature_field.forward(self.X3d_key)
        attn_matcher_prediction = self.attn_matcher.predict(F_2d, F_3d, grid_hw=(Hout, Wout))

        softmax_logits = attn_matcher_prediction['softmax_logits']
        scaled_logits = softmax_logits / self.attn_matcher.temperature

        # Two-way matching loss
        # Skip if there is no visible key-Gaussian in this frame
        if not has_targets:
            return render_pkg, None, {}

        if matching_loss_type == "dense":
            matching_loss = compute_dense_two_way_loss(scaled_logits, dense_targets, (Hout, Wout), self.encdec_params.downsample_rate,
                                                      neutral_radius_px=self.matcher_opt_params.loss_neutral_radius_px,
                                                      soft_targets=self.matcher_opt_params.loss_soft_targets)
        else:
            matches = [torch.stack([match_2d_idxs, match_3d_idxs], dim = 1) for match_2d_idxs, match_3d_idxs in zip(match_2d_idxs_list, match_3d_idxs_list)]
            matching_loss = compute_sparse_two_way_loss(scaled_logits, matches)
        total_loss, ind_values = self.add_loss_func(total_loss, ind_values, matching_loss, self.matcher_opt_params.lambda_matching, "match_loss")
        return render_pkg, total_loss, ind_values


