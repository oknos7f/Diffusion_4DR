import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModelForDepthEstimation


def _load_depth_model_local_first(model_id: str) -> nn.Module:
    try:
        return AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True)
    except Exception:
        return AutoModelForDepthEstimation.from_pretrained(model_id)


class CycleConsistencyLossModule(nn.Module):
    """
    Phase 3 (M3): ControlNet++-Style Cycle-Consistency & Perceptual Structure Auxiliary Loss.

    100% Frozen Foundation Teachers (0 trainable params, 0 LiDAR):
      1. Frozen `depth-anything/Depth-Anything-V2-Small-hf` (~25M params, ~50 MB in bf16):
         - Dense Scale/Shift-Invariant Depth Consistency between decoded 1-step `x0_hat` and Real CAM
           (weighted higher at 4D Radar active regions).
         - Direct Radar-Anchored Depth Consistency (RDC-Direct): aligns `pred_disp` at active
           4D Radar pixels directly with inverse physical radar depth `1 / Z_radar`.
      2. Frozen `VGG16` multi-scale normalized features (`relu1_2..relu4_3`, ~15M params, ~30 MB in bf16):
         - Suppresses vehicle/road geometric deformation and preserves sharp object boundaries.

    Evaluated strictly at low-noise timesteps (`t <= cycle_t_thresh`, up to `max_cycle_samples`
    per micro-batch) at exact 4:3 ViT-patch14 resolution `(252, 336)` for minimal VRAM overhead
    on RTX 4080 SUPER (16 GB).
    """

    def __init__(
        self,
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        eval_height: int = 252,
        eval_width: int = 336,
        depth_weight: float = 0.05,
        percep_weight: float = 0.05,
        radar_anchor_ratio: float = 0.35,
    ):
        super().__init__()
        self.eval_height = int(eval_height)
        self.eval_width = int(eval_width)
        self.depth_weight = float(depth_weight)
        self.percep_weight = float(percep_weight)
        self.radar_anchor_ratio = float(radar_anchor_ratio)

        # 1. Frozen Depth Anything V2 Small
        self.depth_model = _load_depth_model_local_first(depth_model_id)
        self.depth_model.eval()
        for p in self.depth_model.parameters():
            p.requires_grad = False

        # 2. Frozen VGG16 multi-scale perceptual extractor (relu1_2..relu4_3)
        try:
            vgg_feats = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        except Exception:
            vgg_feats = models.vgg16(pretrained=True).features
        self.vgg_slices = nn.ModuleList(
            [
                vgg_feats[:4],    # relu1_2
                vgg_feats[4:9],   # relu2_2
                vgg_feats[9:16],  # relu3_3
                vgg_feats[16:23], # relu4_3
            ]
        )
        self.vgg_slices.eval()
        for p in self.vgg_slices.parameters():
            p.requires_grad = False

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        # Teachers must NEVER switch out of eval mode
        super().train(False)
        self.depth_model.eval()
        self.vgg_slices.eval()
        return self

    def cast_teachers(self, device: torch.device, dtype: torch.dtype):
        self.depth_model.to(device=device, dtype=dtype)
        self.vgg_slices.to(device=device, dtype=dtype)
        self.im_mean = self.im_mean.to(device=device, dtype=torch.float32)
        self.im_std = self.im_std.to(device=device, dtype=torch.float32)

    def _normalize_rgb(self, img01: torch.Tensor) -> torch.Tensor:
        mean = self.im_mean.to(device=img01.device, dtype=img01.dtype)
        std = self.im_std.to(device=img01.device, dtype=img01.dtype)
        return (img01 - mean) / std

    def _extract_vgg_feats(self, norm_img: torch.Tensor):
        t_dtype = next(self.vgg_slices.parameters()).dtype
        x = norm_img.to(dtype=t_dtype)
        feats = []
        for sl in self.vgg_slices:
            x = sl(x)
            feats.append(F.normalize(x.float(), dim=1, eps=1e-6))
        return feats

    @staticmethod
    def _standardize_map(d: torch.Tensor) -> torch.Tensor:
        # d: (B, H, W)
        mean = d.mean(dim=(1, 2), keepdim=True)
        std = d.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
        return (d - mean) / std

    def forward(
        self,
        pred_img01: torch.Tensor,
        real_img01: torch.Tensor,
        raw_radar_cond: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            pred_img01:     (K, 3, H, W) differentiable decoded 1-step predicted RGB in [0, 1]
            real_img01:     (K, 3, H, W) ground-truth paired CAM RGB in [0, 1]
            raw_radar_cond: (K, C, H, W) raw 2D radar condition tensor
            sample_weights: (K,) timestep trust weights in (0, 1]
        Returns:
            (total_aux_loss, metrics_dict)
        """
        device = pred_img01.device
        teacher_dtype = next(self.depth_model.parameters()).dtype
        k_bsz = pred_img01.shape[0]
        sw = sample_weights.to(device=device, dtype=torch.float32)

        # Resize both to exact 4:3 ViT-patch14 resolution (252x336)
        pred_rs = F.interpolate(
            pred_img01.float(), size=(self.eval_height, self.eval_width), mode="bilinear", align_corners=False
        )
        real_rs = F.interpolate(
            real_img01.float(), size=(self.eval_height, self.eval_width), mode="bilinear", align_corners=False
        )
        pred_norm = self._normalize_rgb(pred_rs)
        real_norm = self._normalize_rgb(real_rs)

        # ------------------------------------------------------------------
        # 1. Depth Consistency Loss (Dense Distillation + Direct Radar Anchor)
        # ------------------------------------------------------------------
        loss_depth_total = torch.zeros((), device=device, dtype=torch.float32)
        if self.depth_weight > 0.0:
            def _run_depth(x_in: torch.Tensor) -> torch.Tensor:
                return self.depth_model(pixel_values=x_in.to(dtype=teacher_dtype)).predicted_depth.float()

            pred_disp = torch.utils.checkpoint.checkpoint(_run_depth, pred_norm, use_reentrant=False)
            with torch.no_grad():
                real_disp = self.depth_model(pixel_values=real_norm.to(dtype=teacher_dtype)).predicted_depth.float()

            if pred_disp.shape[-2:] != (self.eval_height, self.eval_width):
                pred_disp = F.interpolate(
                    pred_disp.unsqueeze(1), size=(self.eval_height, self.eval_width), mode="bilinear", align_corners=False
                ).squeeze(1)
                real_disp = F.interpolate(
                    real_disp.unsqueeze(1), size=(self.eval_height, self.eval_width), mode="bilinear", align_corners=False
                ).squeeze(1)

            pred_std = self._standardize_map(pred_disp)
            real_std = self._standardize_map(real_disp)

            # Extract radar confidence & log-nearness at eval resolution
            c_in = raw_radar_cond.shape[1]
            near_raw = raw_radar_cond[:, 1:2].float()
            if c_in >= 8:
                conf_raw = raw_radar_cond[:, 4:5].float().clamp(0.0, 1.0)
            elif c_in == 6:
                conf_raw = raw_radar_cond[:, 3:4].float().clamp(0.0, 1.0)
            else:
                conf_raw = ((raw_radar_cond[:, 0:1] > 0.004) | (near_raw > 0.004)).float()

            conf_rs = F.interpolate(
                conf_raw, size=(self.eval_height, self.eval_width), mode="bilinear", align_corners=False
            ).squeeze(1)  # (K, H, W)
            near_rs = F.interpolate(
                near_raw, size=(self.eval_height, self.eval_width), mode="nearest"
            ).squeeze(1)  # (K, H, W)

            # Dense depth loss weighted higher on radar-occupied geometry
            pix_w = 1.0 + 2.0 * conf_rs
            pix_w = pix_w / pix_w.mean(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            dense_err = (F.smooth_l1_loss(pred_std, real_std, reduction="none") * pix_w).mean(dim=(1, 2))
            loss_dense = (dense_err * sw).mean()

            # Direct Radar-Anchored Depth Consistency (RDC-Direct)
            anchor_losses = []
            log_max = math.log1p(405.0)
            for idx in range(k_bsz):
                act = conf_rs[idx] > 0.25
                if int(act.sum().item()) >= 16:
                    n_u = ((near_rs[idx][act] - 0.10) / 0.90).clamp(0.0, 1.0)
                    z_rad = torch.expm1((1.0 - n_u) * log_max).clamp(1.5, 120.0)
                    disp_rad = 1.0 / z_rad
                    dp_a = pred_disp[idx][act]
                    dp_a_n = (dp_a - dp_a.mean()) / dp_a.std().clamp(min=1e-4)
                    dr_a_n = (disp_rad - disp_rad.mean()) / disp_rad.std().clamp(min=1e-4)
                    anchor_losses.append(F.smooth_l1_loss(dp_a_n, dr_a_n) * sw[idx])
            if anchor_losses:
                loss_anchor = torch.stack(anchor_losses).mean()
                loss_depth_total = (1.0 - self.radar_anchor_ratio) * loss_dense + self.radar_anchor_ratio * loss_anchor
            else:
                loss_depth_total = loss_dense

        # ------------------------------------------------------------------
        # 2. Multi-Scale VGG16 Perceptual Structure Loss
        # ------------------------------------------------------------------
        loss_percep = torch.zeros((), device=device, dtype=torch.float32)
        if self.percep_weight > 0.0:
            with torch.no_grad():
                r_feats = self._extract_vgg_feats(real_norm)

            def _vgg_loss_fn(x_in: torch.Tensor) -> torch.Tensor:
                pf_list = self._extract_vgg_feats(x_in)
                acc = torch.zeros(k_bsz, device=x_in.device, dtype=torch.float32)
                for pf, rf in zip(pf_list, r_feats):
                    acc = acc + ((pf - rf) ** 2).sum(dim=1).mean(dim=(1, 2))
                return (acc / float(len(pf_list)) * sw).mean()

            loss_percep = torch.utils.checkpoint.checkpoint(_vgg_loss_fn, pred_norm, use_reentrant=False)

        total_aux = self.depth_weight * loss_depth_total + self.percep_weight * loss_percep
        return total_aux, {
            "cycle_depth_loss": loss_depth_total.detach(),
            "cycle_percep_loss": loss_percep.detach(),
            "cycle_total_loss": total_aux.detach(),
        }
