"""
E-Core Multi-Pillar Evaluation Suite for Diffusion_4DR (ENHANCEMENT.md Sec. 6).

Implements leak-free evaluation on Val (9 sequences, 1,669 frames) and Holdout (seq 05 & 37, 371 frames):
  - Pillar 1 (Distributional & Perceptual Realism): CMMD (CLIP ViT-L/14-336), FD-DINOv2 (ViT-L/14),
    FID (Inception-v3), IS (Inception-v3), Paired DINOv2 Cosine Sim, Paired VGG16 Perceptual Dist.
  - Pillar 2 (4D Radar <-> Gen CAM Geometric & Physical Alignment):
    * RDC (Radar-Anchored Depth Consistency via Frozen Depth Anything V2 + Real CAM Oracle)
    * ODA (Object-Level Detection Alignment via Faster R-CNN v2 vs. cleaned label_2 & Real Oracle,
      stratified by class and radar point density inside 3D GT boxes)
  - Pillar 3 (Controllability & Multi-Seed Consistency):
    * Cross-Seed Depth L1/Std, Cross-Seed BBox IoU Agreement, Conditional Perceptual Diversity,
      Disentanglement Ratio (DR), and optional Counterfactual Deletion / Shift Perturbation Tests.
  - Pillar 5 (Structured Qualitative Diagnostics):
    * 4-Panel Diagnostic Visual Sheets [2D Radar Cond | Real CAM + RPC | Gen CAM + RPC + BBox | Depth Diff].

Strict Invariants:
  - No LiDAR data or calibration is ever accessed.
  - Ground-truth `label_2` and Real CAM are NEVER passed to the generator; they are used strictly
    for offline evaluation metrics and diagnostic comparison sheets.
"""

import gc
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import models, transforms
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from tqdm.auto import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForDepthEstimation,
    CLIPImageProcessor,
    CLIPVisionModel,
)

from .dataset import (
    TJ4D_RAW_HEIGHT,
    TJ4D_RAW_WIDTH,
    load_kitti_calib,
    load_radar_point_cloud,
    resolve_tj4d_paths,
)


# COCO category IDs -> TJ4DRadSet evaluation classes
# (Matches TJ4DRadSet paper mapping: Bus->Truck, Motorcyclist/Bicycle->Cyclist)
COCO_TO_TJ4D: Dict[int, str] = {
    1: "Pedestrian",   # person
    2: "Cyclist",      # bicycle
    3: "Car",          # car
    4: "Cyclist",      # motorcycle
    6: "Truck",        # bus
    8: "Truck",        # truck
}
TJ4D_EVAL_CLASSES: Tuple[str, ...] = ("Car", "Truck", "Cyclist", "Pedestrian")


def resolve_label2_dir(data_dir: str = "dataset") -> str:
    """
    Locates the complete 7,757-frame `label_2` directory (including val/holdout frames)
    for evaluation-only ODA metrics.
    """
    candidates = [
        os.path.join(data_dir, "TJ4DRadSet_Public2", "label_2"),
        os.path.join(data_dir, "TJ4DRadSet_Public1", "TJ4DRadSet_4DRadar", "training", "label_2"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError(f"Could not find TJ4DRadSet label_2 directory under '{data_dir}'.")


def load_cleaned_gt_boxes(
    label_path: str,
    raw_w: int = TJ4D_RAW_WIDTH,
    raw_h: int = TJ4D_RAW_HEIGHT,
    min_box_side: float = 10.0,
) -> List[Dict[str, Any]]:
    """
    Parses a KITTI-format TJ4DRadSet `label_2/*.txt` file and applies the cleaning rules
    documented in `dataset/DATASET.md` Sec. 6:
      - Drop objects behind camera (`z <= 0`)
      - Drop extreme projection outliers (`|coord| > 1e4`)
      - Clip 2D bbox to `[0, raw_w] x [0, raw_h]`
      - Drop degenerate clipped boxes (`w < min_box_side` or `h < min_box_side`)
      - Retain 3D box parameters (h, w, l, x, y, z, ry) for radar-point density stratification
    """
    if not os.path.isfile(label_path):
        return []
    boxes: List[Dict[str, Any]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            cls_name = parts[0]
            if cls_name not in TJ4D_EVAL_CLASSES:
                continue
            vals = [float(x) for x in parts[4:15]]
            x1, y1, x2, y2 = vals[0], vals[1], vals[2], vals[3]
            h3d, w3d, l3d = vals[4], vals[5], vals[6]
            cx, cy, cz, ry = vals[7], vals[8], vals[9], vals[10]

            if cz <= 0.1:
                continue
            if any(abs(c) > 1e4 or not math.isfinite(c) for c in (x1, y1, x2, y2)):
                continue

            cx1 = max(0.0, min(float(raw_w), x1))
            cy1 = max(0.0, min(float(raw_h), y1))
            cx2 = max(0.0, min(float(raw_w), x2))
            cy2 = max(0.0, min(float(raw_h), y2))
            if (cx2 - cx1) < min_box_side or (cy2 - cy1) < min_box_side:
                continue

            boxes.append(
                {
                    "class": cls_name,
                    "bbox": [cx1, cy1, cx2, cy2],
                    "dim_3d": [h3d, w3d, l3d],
                    "loc_3d": [cx, cy, cz],
                    "ry": ry,
                }
            )
    return boxes


def count_radar_points_in_gt_box(
    pts_cam: np.ndarray,
    gt_box: Dict[str, Any],
) -> int:
    """
    Counts how many 4D Radar points (already transformed to rectified camera coords)
    fall inside a TJ4DRadSet 3D camera-frame bounding box (bottom-center convention).
    """
    if pts_cam.shape[0] == 0:
        return 0
    h, w, l = gt_box["dim_3d"]
    cx, cy, cz = gt_box["loc_3d"]
    ry = gt_box["ry"]

    # Translate points relative to box bottom center
    dx = pts_cam[:, 0] - cx
    dy = pts_cam[:, 1] - cy  # camera Y points down; box occupies [-h, 0] in dy
    dz = pts_cam[:, 2] - cz

    # Rotate by -ry around camera Y axis into box local frame (x_local along length l, z_local along width w)
    cos_r = math.cos(ry)
    sin_r = math.sin(ry)
    x_loc = cos_r * dx - sin_r * dz
    z_loc = sin_r * dx + cos_r * dz

    inside = (
        (np.abs(x_loc) <= (l * 0.5 + 0.15))
        & (np.abs(z_loc) <= (w * 0.5 + 0.15))
        & (dy >= -(h + 0.15))
        & (dy <= 0.15)
    )
    return int(np.sum(inside))


def transform_radar_to_camera_points(
    points: np.ndarray,
    calib: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transforms (N, 8) 4D Radar points to rectified camera coordinates and projects to raw (1280x960) pixels.
    Returns (pts_cam_xyz [M, 3], u_raw [M], v_raw [M]) for all points with Z_cam > 0.1.
    """
    if points.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    xyz = points[:, :3].astype(np.float64)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    cam_mat = calib["R0_rect"] @ calib["Tr_velo_to_cam"]
    pts_cam_h = (cam_mat @ np.hstack([xyz, ones]).T).T
    z_cam = pts_cam_h[:, 2]
    valid = z_cam > 0.1
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    pts_cam_h = pts_cam_h[valid]
    proj = (calib["P2"] @ pts_cam_h.T).T
    u_raw = (proj[:, 0] / proj[:, 2]).astype(np.float32)
    v_raw = (proj[:, 1] / proj[:, 2]).astype(np.float32)
    return pts_cam_h[:, :3].astype(np.float32), u_raw, v_raw


# ==============================================================================
# Pillar 1: Distributional & Perceptual Metrics (CMMD, FD-DINOv2, FID, IS, VGG)
# ==============================================================================

def compute_cmmd(
    real_embeds: np.ndarray,
    gen_embeds: np.ndarray,
    sigma: float = 10.0,
    scale: float = 1000.0,
) -> float:
    """
    Computes CMMD (CLIP Maximum Mean Discrepancy with RBF kernel) per Jayasumana et al., CVPR 2024.
    Unbiased estimator suitable for small sample sizes (371 ~ 1,669 frames).
    """
    x = torch.from_numpy(real_embeds.astype(np.float32))
    y = torch.from_numpy(gen_embeds.astype(np.float32))
    x_sq = (x * x).sum(dim=1, keepdim=True)
    y_sq = (y * y).sum(dim=1, keepdim=True)

    gamma = 1.0 / (2.0 * sigma * sigma)
    d_xx = torch.clamp(x_sq + x_sq.T - 2.0 * (x @ x.T), min=0.0)
    d_yy = torch.clamp(y_sq + y_sq.T - 2.0 * (y @ y.T), min=0.0)
    d_xy = torch.clamp(x_sq + y_sq.T - 2.0 * (x @ y.T), min=0.0)

    k_xx = torch.exp(-gamma * d_xx)
    k_yy = torch.exp(-gamma * d_yy)
    k_xy = torch.exp(-gamma * d_xy)

    m = x.shape[0]
    n = y.shape[0]
    if m > 1:
        sum_xx = (k_xx.sum() - k_xx.diag().sum()) / (m * (m - 1))
    else:
        sum_xx = k_xx.mean()
    if n > 1:
        sum_yy = (k_yy.sum() - k_yy.diag().sum()) / (n * (n - 1))
    else:
        sum_yy = k_yy.mean()
    sum_xy = k_xy.mean()

    mmd2 = max(0.0, float((sum_xx + sum_yy - 2.0 * sum_xy).item()))
    return float(scale * mmd2)


def compute_frechet_distance(real_feats: np.ndarray, gen_feats: np.ndarray, eps: float = 1e-6) -> float:
    """
    Exact Fréchet Distance between two sets of feature vectors (used for FID and FD-DINOv2).
    """
    x = real_feats.astype(np.float64)
    y = gen_feats.astype(np.float64)
    mu1, mu2 = np.mean(x, axis=0), np.mean(y, axis=0)
    sigma1 = np.cov(x, rowvar=False)
    sigma2 = np.cov(y, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(0.0, fd)


def compute_inception_score(logits: np.ndarray, num_splits: int = 10) -> Tuple[float, float]:
    probs = F.softmax(torch.from_numpy(logits.astype(np.float32)), dim=1).numpy()
    scores = []
    n = len(probs)
    splits = min(num_splits, max(1, n))
    split_size = max(n // splits, 1)
    for i in range(splits):
        part = probs[i * split_size : (i + 1) * split_size]
        if len(part) == 0:
            continue
        py = np.mean(part, axis=0, keepdims=True)
        kl = np.sum(part * (np.log(np.clip(part, 1e-10, None)) - np.log(np.clip(py, 1e-10, None))), axis=1)
        scores.append(float(np.exp(np.mean(kl))))
    return (float(np.mean(scores)), float(np.std(scores))) if scores else (0.0, 0.0)


class VGGPerceptualExtractor(nn.Module):
    """
    Lightweight LPIPS-style multi-layer VGG16 normalized feature extractor (no external lpips pip needed).
    Computes normalized feature maps across conv1_2, conv2_2, conv3_3, conv4_3, conv5_3.
    """

    def __init__(self):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        except Exception:
            vgg = models.vgg16(pretrained=True).features
        self.slices = nn.ModuleList(
            [
                vgg[:4],    # relu1_2
                vgg[4:9],   # relu2_2
                vgg[9:16],  # relu3_3
                vgg[16:23], # relu4_3
                vgg[23:30], # relu5_3
            ]
        )
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, img01: torch.Tensor) -> List[torch.Tensor]:
        x = F.interpolate(img01, size=(256, 256), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        feats = []
        for sl in self.slices:
            x = sl(x)
            feats.append(F.normalize(x, dim=1, eps=1e-6))
        return feats

    @torch.inference_mode()
    def distance(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        fa = self.forward(img_a)
        fb = self.forward(img_b)
        dists = torch.zeros(img_a.shape[0], device=img_a.device, dtype=torch.float32)
        for a, b in zip(fa, fb):
            dists += ((a - b) ** 2).mean(dim=(1, 2, 3))
        return dists / len(fa)


# ==============================================================================
# Pillar 2: RDC (Depth Anything V2) & ODA (Object Detection Alignment)
# ==============================================================================

def compute_rdc_for_frame(
    pred_disp: np.ndarray,
    u_raw: np.ndarray,
    v_raw: np.ndarray,
    z_cam: np.ndarray,
    raw_w: int = TJ4D_RAW_WIDTH,
    raw_h: int = TJ4D_RAW_HEIGHT,
    min_depth: float = 1.5,
    max_depth: float = 120.0,
) -> Optional[Dict[str, Any]]:
    """
    Computes Radar-Anchored Depth Consistency (RDC) for a single frame:
      - Samples `pred_disp` (H, W) at projected 4D Radar coordinates `(u_raw, v_raw)`
      - Computes monotonic Spearman rank correlation `rho(pred_disp, 1 / z_cam)`
      - Fits affine scale & shift `(s, t)` mapping `pred_disp -> 1 / z_cam` via least squares
      - Evaluates AbsRel, RMSE(m), delta_1 (<1.25), overall and per distance bucket:
        Near (<25m), Mid (25-50m), Far (50-70m), VeryFar (>70m).
    """
    h, w = pred_disp.shape
    in_bounds = (
        (u_raw >= 0.0)
        & (u_raw < float(raw_w))
        & (v_raw >= 0.0)
        & (v_raw < float(raw_h))
        & (z_cam >= min_depth)
        & (z_cam <= max_depth)
    )
    if np.sum(in_bounds) < 10:
        return None

    u_s = np.clip(np.rint((u_raw[in_bounds] + 0.5) * (w / float(raw_w)) - 0.5).astype(np.int32), 0, w - 1)
    v_s = np.clip(np.rint((v_raw[in_bounds] + 0.5) * (h / float(raw_h)) - 0.5).astype(np.int32), 0, h - 1)
    z_gt = z_cam[in_bounds].astype(np.float64)
    disp_gt = 1.0 / z_gt
    d_pred = pred_disp[v_s, u_s].astype(np.float64)

    if np.std(d_pred) < 1e-8 or np.std(disp_gt) < 1e-8:
        return None

    rho_val = float(spearmanr(d_pred, disp_gt).statistic)
    if not math.isfinite(rho_val):
        rho_val = 0.0

    # Affine least-squares fit: s * d_pred + t ≈ 1 / z_gt
    A = np.stack([d_pred, np.ones_like(d_pred)], axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, disp_gt, rcond=None)
    s, t = float(sol[0]), float(sol[1])
    if s < 0.0:
        s = 0.0
        t = float(np.mean(disp_gt))

    disp_aligned = np.clip(s * d_pred + t, 1.0 / 405.0, 1.0 / 0.5)
    z_pred = 1.0 / disp_aligned

    abs_rel = np.abs(z_pred - z_gt) / z_gt
    sq_err = (z_pred - z_gt) ** 2
    ratio = np.maximum(z_pred / z_gt, z_gt / z_pred)
    delta1 = (ratio < 1.25).astype(np.float64)

    res: Dict[str, Any] = {
        "n_pts": int(z_gt.size),
        "spearman_rho": rho_val,
        "abs_rel": float(np.mean(abs_rel)),
        "rmse": float(np.sqrt(np.mean(sq_err))),
        "delta1": float(np.mean(delta1)),
        "buckets": {},
    }

    buckets = [
        ("near_lt25m", z_gt < 25.0),
        ("mid_25_50m", (z_gt >= 25.0) & (z_gt < 50.0)),
        ("far_50_70m", (z_gt >= 50.0) & (z_gt < 70.0)),
        ("vfar_gt70m", z_gt >= 70.0),
    ]
    for bname, bmask in buckets:
        if np.sum(bmask) >= 3:
            res["buckets"][bname] = {
                "abs_rel": float(np.mean(abs_rel[bmask])),
                "rmse": float(np.sqrt(np.mean(sq_err[bmask]))),
                "delta1": float(np.mean(delta1[bmask])),
                "count": int(np.sum(bmask)),
            }
    return res


def aggregate_rdc(frame_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not frame_results:
        return {}
    out: Dict[str, Any] = {
        "frames_evaluated": len(frame_results),
        "spearman_rho": float(np.mean([r["spearman_rho"] for r in frame_results])),
        "abs_rel": float(np.mean([r["abs_rel"] for r in frame_results])),
        "rmse_m": float(np.mean([r["rmse"] for r in frame_results])),
        "delta1": float(np.mean([r["delta1"] for r in frame_results])),
        "by_distance": {},
    }
    for bname in ("near_lt25m", "mid_25_50m", "far_50_70m", "vfar_gt70m"):
        vals = [r["buckets"][bname] for r in frame_results if bname in r["buckets"]]
        if vals:
            out["by_distance"][bname] = {
                "frames": len(vals),
                "abs_rel": float(np.mean([v["abs_rel"] for v in vals])),
                "rmse_m": float(np.mean([v["rmse"] for v in vals])),
                "delta1": float(np.mean([v["delta1"] for v in vals])),
            }
    return out


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def _compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate([[0.0], recalls, [1.0]])
    mpre = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_oda_predictions(
    preds_by_frame: Dict[str, List[Dict[str, Any]]],
    gts_by_frame: Dict[str, List[Dict[str, Any]]],
    iou_thresh: float = 0.5,
    score_thresh: float = 0.35,
) -> Dict[str, Any]:
    """
    Evaluates 2D Object-Level Detection Alignment (ODA):
      - Class-wise AP@0.5 & mAP@0.5 (using all predictions above score 0.05 ranked by confidence)
      - Operating-point Precision, Recall, F1@0.5, Mean Box Center Error (px) at `score_thresh`
      - Radar-point density stratified Recall (pts >= 3, pts 1~2, pts == 0) when `radar_pts` is annotated on GTs
    """
    frame_ids = sorted(set(gts_by_frame.keys()) | set(preds_by_frame.keys()))

    # 1. Per-class AP@0.5
    per_class_ap: Dict[str, float] = {}
    per_class_stats: Dict[str, Dict[str, float]] = {}

    total_tp = 0
    total_fp = 0
    total_gt = 0
    center_errors: List[float] = []

    density_hits = {"pts_ge3": [0, 0], "pts_1_2": [0, 0], "pts_0": [0, 0]}  # [matched, total]

    for cls_name in TJ4D_EVAL_CLASSES:
        all_preds: List[Tuple[float, str, List[float]]] = []
        gt_map: Dict[str, Tuple[np.ndarray, np.ndarray, List[Optional[int]]]] = {}
        cls_gt_total = 0

        for fid in frame_ids:
            g_list = [g for g in gts_by_frame.get(fid, []) if g["class"] == cls_name]
            cls_gt_total += len(g_list)
            g_boxes = np.array([g["bbox"] for g in g_list], dtype=np.float32).reshape(-1, 4)
            g_rpts = [g.get("radar_pts") for g in g_list]
            gt_map[fid] = (g_boxes, np.zeros(len(g_list), dtype=bool), g_rpts)

            for p in preds_by_frame.get(fid, []):
                if p["class"] == cls_name:
                    all_preds.append((float(p["score"]), fid, p["bbox"]))

        all_preds.sort(key=lambda x: x[0], reverse=True)
        tps = np.zeros(len(all_preds), dtype=np.float32)
        fps = np.zeros(len(all_preds), dtype=np.float32)

        for idx, (score, fid, pbox) in enumerate(all_preds):
            g_boxes, matched, _ = gt_map[fid]
            if g_boxes.shape[0] == 0:
                fps[idx] = 1.0
                continue
            ious = _box_iou_matrix(np.array([pbox], dtype=np.float32), g_boxes)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thresh and not matched[best_j]:
                tps[idx] = 1.0
                matched[best_j] = True
            else:
                fps[idx] = 1.0

        if cls_gt_total > 0 and len(all_preds) > 0:
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            rec = cum_tp / float(cls_gt_total)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
            ap = _compute_ap_from_pr(rec, prec)
        else:
            ap = 0.0
        per_class_ap[cls_name] = ap

        # Operating-point precision/recall/F1/center-error at `score_thresh`
        op_tp = 0
        op_fp = 0
        for fid in frame_ids:
            g_boxes, _, g_rpts = gt_map[fid]
            p_list = [p for p in preds_by_frame.get(fid, []) if p["class"] == cls_name and p["score"] >= score_thresh]
            p_list.sort(key=lambda x: x["score"], reverse=True)
            matched_op = np.zeros(g_boxes.shape[0], dtype=bool)
            for p in p_list:
                if g_boxes.shape[0] == 0:
                    op_fp += 1
                    continue
                pbox = np.array([p["bbox"]], dtype=np.float32)
                ious = _box_iou_matrix(pbox, g_boxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thresh and not matched_op[best_j]:
                    op_tp += 1
                    matched_op[best_j] = True
                    # Box center error in raw 1280x960 pixels
                    pcx = 0.5 * (p["bbox"][0] + p["bbox"][2])
                    pcy = 0.5 * (p["bbox"][1] + p["bbox"][3])
                    gcx = 0.5 * (g_boxes[best_j, 0] + g_boxes[best_j, 2])
                    gcy = 0.5 * (g_boxes[best_j, 1] + g_boxes[best_j, 3])
                    center_errors.append(float(math.hypot(pcx - gcx, pcy - gcy)))
                else:
                    op_fp += 1

            for j, rpts in enumerate(g_rpts):
                if rpts is None:
                    continue
                key = "pts_ge3" if rpts >= 3 else ("pts_1_2" if rpts >= 1 else "pts_0")
                density_hits[key][1] += 1
                if matched_op[j]:
                    density_hits[key][0] += 1

        op_prec = op_tp / max(op_tp + op_fp, 1)
        op_rec = op_tp / max(cls_gt_total, 1)
        op_f1 = (2.0 * op_prec * op_rec / max(op_prec + op_rec, 1e-8)) if (op_prec + op_rec) > 0 else 0.0
        per_class_stats[cls_name] = {
            "ap50": float(ap),
            "gt_count": int(cls_gt_total),
            "precision": float(op_prec),
            "recall": float(op_rec),
            "f1": float(op_f1),
        }
        total_tp += op_tp
        total_fp += op_fp
        total_gt += cls_gt_total

    valid_aps = [per_class_ap[c] for c in TJ4D_EVAL_CLASSES if per_class_stats[c]["gt_count"] > 0]
    overall_prec = total_tp / max(total_tp + total_fp, 1)
    overall_rec = total_tp / max(total_gt, 1)
    overall_f1 = (2.0 * overall_prec * overall_rec / max(overall_prec + overall_rec, 1e-8)) if (overall_prec + overall_rec) > 0 else 0.0

    density_recall = {}
    for k, (hit, tot) in density_hits.items():
        if tot > 0:
            density_recall[k] = {"recall": float(hit / tot), "matched": int(hit), "total": int(tot)}

    return {
        "mAP50": float(np.mean(valid_aps)) if valid_aps else 0.0,
        "precision": float(overall_prec),
        "recall": float(overall_rec),
        "f1": float(overall_f1),
        "mean_center_err_px": float(np.mean(center_errors)) if center_errors else float("nan"),
        "matched_boxes": int(total_tp),
        "total_gt_boxes": int(total_gt),
        "per_class": per_class_stats,
        "by_radar_density": density_recall,
    }


# ==============================================================================
# Unified E-Core Evaluator
# ==============================================================================

class ECoreEvaluator:
    """
    Loads frozen evaluation backbones on-demand (one at a time to stay well within 16 GB VRAM),
    caches Real CAM features/depths/detections for reproducibility and speed, and computes
    all Pillar 1/2/3/5 metrics for any generated image directory or in-memory tensor batch.
    """

    def __init__(
        self,
        data_dir: str = "dataset",
        real_cache_dir: str = os.path.join("outputs", "eval", "_real_cache"),
        device: str = "cuda",
        batch_size: int = 16,
    ):
        self.data_dir = data_dir
        self.paths = resolve_tj4d_paths(data_dir)
        self.label2_dir = resolve_label2_dir(data_dir)
        self.real_cache_dir = real_cache_dir
        os.makedirs(self.real_cache_dir, exist_ok=True)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self._calib_cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _get_calib(self, fid: str) -> Dict[str, np.ndarray]:
        seq = fid[:2]
        if seq not in self._calib_cache:
            self._calib_cache[seq] = load_kitti_calib(os.path.join(self.paths["calib_dir"], f"{fid}.txt"))
        return self._calib_cache[seq]

    @staticmethod
    def _load_pil_list(img_paths: Sequence[str]) -> List[Image.Image]:
        imgs = []
        for p in img_paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        return imgs

    def _clear_cuda(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Feature Extractors (each loads model, extracts, and frees GPU memory cleanly)
    # --------------------------------------------------------------------------
    @torch.inference_mode()
    def extract_clip_embeddings(self, img_paths: Sequence[str], desc: str = "CLIP (CMMD)") -> np.ndarray:
        model_id = "openai/clip-vit-large-patch14-336"
        processor = CLIPImageProcessor.from_pretrained(model_id)
        model = CLIPVisionModel.from_pretrained(model_id).to(self.device).eval()
        all_embs = []
        for i in tqdm(range(0, len(img_paths), self.batch_size), desc=desc, leave=False):
            pils = self._load_pil_list(img_paths[i : i + self.batch_size])
            inputs = processor(images=pils, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out = model(**inputs).pooler_output
            all_embs.append(out.float().cpu().numpy())
        del model, processor
        self._clear_cuda()
        return np.concatenate(all_embs, axis=0)

    @torch.inference_mode()
    def extract_dinov2_embeddings(self, img_paths: Sequence[str], desc: str = "DINOv2") -> np.ndarray:
        model_id = "facebook/dinov2-large"
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        all_embs = []
        for i in tqdm(range(0, len(img_paths), self.batch_size), desc=desc, leave=False):
            pils = self._load_pil_list(img_paths[i : i + self.batch_size])
            inputs = processor(images=pils, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out = model(**inputs).last_hidden_state[:, 0, :]  # CLS token (1024-d)
            all_embs.append(out.float().cpu().numpy())
        del model, processor
        self._clear_cuda()
        return np.concatenate(all_embs, axis=0)

    @torch.inference_mode()
    def extract_inception_features_and_logits(
        self, img_paths: Sequence[str], desc: str = "Inception (FID/IS)"
    ) -> Tuple[np.ndarray, np.ndarray]:
        try:
            inc = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, transform_input=True).to(self.device)
        except Exception:
            inc = models.inception_v3(pretrained=True, transform_input=True).to(self.device)
        inc.eval()

        pool_buf: List[torch.Tensor] = []

        def _hook(_mod, _inp, output):
            pool_buf.append(output.flatten(1).detach().cpu())

        handle = inc.avgpool.register_forward_hook(_hook)
        tf = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])

        all_logits = []
        for i in tqdm(range(0, len(img_paths), self.batch_size), desc=desc, leave=False):
            pils = self._load_pil_list(img_paths[i : i + self.batch_size])
            batch = torch.stack([tf(im) for im in pils], dim=0).to(self.device)
            logits = inc(batch)
            all_logits.append(logits.float().cpu().numpy())

        handle.remove()
        del inc
        self._clear_cuda()
        feats = torch.cat(pool_buf, dim=0).numpy()
        logits_arr = np.concatenate(all_logits, axis=0)
        return feats, logits_arr

    @torch.inference_mode()
    def compute_paired_vgg_distance(
        self, real_paths: Sequence[str], gen_paths: Sequence[str], desc: str = "VGG Perceptual"
    ) -> float:
        vgg = VGGPerceptualExtractor().to(self.device)
        tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
        dists = []
        for i in tqdm(range(0, len(real_paths), self.batch_size), desc=desc, leave=False):
            r_pils = self._load_pil_list(real_paths[i : i + self.batch_size])
            g_pils = self._load_pil_list(gen_paths[i : i + self.batch_size])
            r_t = torch.stack([tf(im) for im in r_pils], dim=0).to(self.device)
            g_t = torch.stack([tf(im) for im in g_pils], dim=0).to(self.device)
            d = vgg.distance(r_t, g_t)
            dists.append(d.cpu().numpy())
        del vgg
        self._clear_cuda()
        return float(np.mean(np.concatenate(dists, axis=0)))

    @torch.inference_mode()
    def predict_depth_maps(
        self,
        img_paths: Sequence[str],
        out_size: Tuple[int, int] = (384, 512),
        desc: str = "Depth Anything V2",
    ) -> List[np.ndarray]:
        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        depth_maps: List[np.ndarray] = []
        for i in tqdm(range(0, len(img_paths), self.batch_size), desc=desc, leave=False):
            pils = self._load_pil_list(img_paths[i : i + self.batch_size])
            inputs = processor(images=pils, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                pred = model(**inputs).predicted_depth  # (B, H', W')
            pred_resized = F.interpolate(
                pred.unsqueeze(1).float(),
                size=out_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            for dm in pred_resized.cpu().numpy():
                depth_maps.append(dm.astype(np.float32))
        del model, processor
        self._clear_cuda()
        return depth_maps

    @torch.inference_mode()
    def run_object_detector(
        self,
        frame_ids: Sequence[str],
        img_paths: Sequence[str],
        score_min: float = 0.05,
        desc: str = "ODA Detector (FRCNN-v2)",
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Runs Faster R-CNN ResNet50-FPN-v2 and maps detected boxes back to TJ4DRadSet
        raw `1280x960` coordinates for exact apples-to-apples comparison across resolutions.
        """
        detector = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(self.device)
        detector.eval()
        to_tensor = transforms.ToTensor()
        preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}

        det_bs = max(1, min(8, self.batch_size))
        for i in tqdm(range(0, len(img_paths), det_bs), desc=desc, leave=False):
            batch_fids = frame_ids[i : i + det_bs]
            pils = self._load_pil_list(img_paths[i : i + det_bs])
            sizes = [im.size for im in pils]  # (W, H)
            tensors = [to_tensor(im).to(self.device) for im in pils]
            outputs = detector(tensors)
            for fid, (w_im, h_im), out in zip(batch_fids, sizes, outputs):
                sx = float(TJ4D_RAW_WIDTH) / float(w_im)
                sy = float(TJ4D_RAW_HEIGHT) / float(h_im)
                boxes = out["boxes"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                dets = []
                for b, l, s in zip(boxes, labels, scores):
                    if float(s) < score_min:
                        continue
                    cls_name = COCO_TO_TJ4D.get(int(l))
                    if cls_name is None:
                        continue
                    dets.append(
                        {
                            "class": cls_name,
                            "score": float(s),
                            "bbox": [
                                float(b[0] * sx),
                                float(b[1] * sy),
                                float(b[2] * sx),
                                float(b[3] * sy),
                            ],
                        }
                    )
                preds_by_frame[fid] = dets

        del detector
        self._clear_cuda()
        return preds_by_frame

    # --------------------------------------------------------------------------
    # Real CAM Oracle Caching (computed once per split tag, reused across all phases)
    # --------------------------------------------------------------------------
    def get_or_build_real_reference(
        self,
        split_tag: str,
        frame_ids: Sequence[str],
    ) -> Dict[str, Any]:
        cache_npz = os.path.join(self.real_cache_dir, f"{split_tag}_feats.npz")
        cache_json = os.path.join(self.real_cache_dir, f"{split_tag}_meta.json")
        real_paths = [os.path.join(self.paths["image_dir"], f"{fid}.png") for fid in frame_ids]

        if os.path.isfile(cache_npz) and os.path.isfile(cache_json):
            with open(cache_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("frame_ids") == list(frame_ids):
                npz = np.load(cache_npz)
                return {
                    "clip": npz["clip"],
                    "dinov2": npz["dinov2"],
                    "inc_feats": npz["inc_feats"],
                    "inc_logits": npz["inc_logits"],
                    "rdc_oracle": meta["rdc_oracle"],
                    "real_dets": meta["real_dets"],
                    "oda_oracle_vs_gt": meta["oda_oracle_vs_gt"],
                    "gt_boxes": meta["gt_boxes"],
                }

        print(f"[E-Core] Building Real CAM reference cache for '{split_tag}' ({len(frame_ids)} frames)...")
        clip_emb = self.extract_clip_embeddings(real_paths, desc=f"Real CLIP ({split_tag})")
        dino_emb = self.extract_dinov2_embeddings(real_paths, desc=f"Real DINOv2 ({split_tag})")
        inc_feats, inc_logits = self.extract_inception_features_and_logits(
            real_paths, desc=f"Real Inception ({split_tag})"
        )
        real_depths = self.predict_depth_maps(real_paths, out_size=(384, 512), desc=f"Real Depth ({split_tag})")
        real_dets = self.run_object_detector(frame_ids, real_paths, desc=f"Real ODA ({split_tag})")

        # Build GT boxes (with radar point density) and Real Oracle RDC
        gt_boxes: Dict[str, List[Dict[str, Any]]] = {}
        rdc_frames: List[Dict[str, Any]] = []
        for fid, dm in zip(frame_ids, real_depths):
            pts = load_radar_point_cloud(os.path.join(self.paths["velodyne_dir"], f"{fid}.bin"))
            calib = self._get_calib(fid)
            pts_cam, u_raw, v_raw = transform_radar_to_camera_points(pts, calib)

            r_res = compute_rdc_for_frame(dm, u_raw, v_raw, pts_cam[:, 2])
            if r_res is not None:
                rdc_frames.append(r_res)

            gts = load_cleaned_gt_boxes(os.path.join(self.label2_dir, f"{fid}.txt"))
            for g in gts:
                g["radar_pts"] = count_radar_points_in_gt_box(pts_cam, g)
            gt_boxes[fid] = gts

        rdc_oracle = aggregate_rdc(rdc_frames)
        oda_oracle_vs_gt = evaluate_oda_predictions(real_dets, gt_boxes)

        np.savez_compressed(
            cache_npz,
            clip=clip_emb.astype(np.float32),
            dinov2=dino_emb.astype(np.float32),
            inc_feats=inc_feats.astype(np.float32),
            inc_logits=inc_logits.astype(np.float32),
        )
        meta = {
            "frame_ids": list(frame_ids),
            "rdc_oracle": rdc_oracle,
            "real_dets": real_dets,
            "oda_oracle_vs_gt": oda_oracle_vs_gt,
            "gt_boxes": gt_boxes,
        }
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        return {
            "clip": clip_emb,
            "dinov2": dino_emb,
            "inc_feats": inc_feats,
            "inc_logits": inc_logits,
            "rdc_oracle": rdc_oracle,
            "real_dets": real_dets,
            "oda_oracle_vs_gt": oda_oracle_vs_gt,
            "gt_boxes": gt_boxes,
        }

    # --------------------------------------------------------------------------
    # Full Pillar 1 + Pillar 2 Evaluation on a Generated Image Set
    # --------------------------------------------------------------------------
    def evaluate_generated_set(
        self,
        split_tag: str,
        frame_ids: Sequence[str],
        gen_img_paths: Sequence[str],
    ) -> Dict[str, Any]:
        assert len(frame_ids) == len(gen_img_paths)
        ref = self.get_or_build_real_reference(split_tag, frame_ids)
        real_paths = [os.path.join(self.paths["image_dir"], f"{fid}.png") for fid in frame_ids]

        # Pillar 1: Distributional & Perceptual Realism
        gen_clip = self.extract_clip_embeddings(gen_img_paths, desc=f"Gen CLIP ({split_tag})")
        gen_dino = self.extract_dinov2_embeddings(gen_img_paths, desc=f"Gen DINOv2 ({split_tag})")
        gen_inc_feats, gen_inc_logits = self.extract_inception_features_and_logits(
            gen_img_paths, desc=f"Gen Inception ({split_tag})"
        )
        vgg_dist = self.compute_paired_vgg_distance(real_paths, gen_img_paths, desc=f"VGG Dist ({split_tag})")

        cmmd = compute_cmmd(ref["clip"], gen_clip)
        fd_dinov2 = compute_frechet_distance(ref["dinov2"], gen_dino)
        fid_score = compute_frechet_distance(ref["inc_feats"], gen_inc_feats)
        is_mean, is_std = compute_inception_score(gen_inc_logits)
        real_is_mean, _ = compute_inception_score(ref["inc_logits"])

        # Paired DINOv2 cosine similarity
        r_norm = ref["dinov2"] / np.maximum(np.linalg.norm(ref["dinov2"], axis=1, keepdims=True), 1e-8)
        g_norm = gen_dino / np.maximum(np.linalg.norm(gen_dino, axis=1, keepdims=True), 1e-8)
        paired_dino_cos = float(np.mean(np.sum(r_norm * g_norm, axis=1)))

        # Pillar 2A: RDC (Radar-Anchored Depth Consistency)
        gen_depths = self.predict_depth_maps(gen_img_paths, out_size=(384, 512), desc=f"Gen Depth ({split_tag})")
        rdc_frames = []
        for fid, dm in zip(frame_ids, gen_depths):
            pts = load_radar_point_cloud(os.path.join(self.paths["velodyne_dir"], f"{fid}.bin"))
            calib = self._get_calib(fid)
            pts_cam, u_raw, v_raw = transform_radar_to_camera_points(pts, calib)
            r_res = compute_rdc_for_frame(dm, u_raw, v_raw, pts_cam[:, 2])
            if r_res is not None:
                rdc_frames.append(r_res)
        rdc_gen = aggregate_rdc(rdc_frames)
        rdc_real = ref["rdc_oracle"]
        if rdc_gen and rdc_real:
            rdc_gen["delta1_ratio_vs_real"] = float(rdc_gen["delta1"] / max(rdc_real["delta1"], 1e-6))
            rdc_gen["spearman_ratio_vs_real"] = float(
                rdc_gen["spearman_rho"] / max(rdc_real["spearman_rho"], 1e-6)
            )

        # Pillar 2B: ODA (Object-Level Detection Alignment)
        gen_dets = self.run_object_detector(frame_ids, gen_img_paths, desc=f"Gen ODA ({split_tag})")
        oda_vs_gt = evaluate_oda_predictions(gen_dets, ref["gt_boxes"])

        # Pseudo-Oracle comparison: Real CAM detections (score >= 0.5) as reference GT
        real_pseudo_gt: Dict[str, List[Dict[str, Any]]] = {}
        for fid in frame_ids:
            real_pseudo_gt[fid] = [
                {"class": d["class"], "bbox": d["bbox"]}
                for d in ref["real_dets"].get(fid, [])
                if d["score"] >= 0.5
            ]
        oda_vs_real = evaluate_oda_predictions(gen_dets, real_pseudo_gt)

        return {
            "split_tag": split_tag,
            "num_frames": len(frame_ids),
            "pillar1_realism": {
                "CMMD": cmmd,
                "FD_DINOv2": fd_dinov2,
                "FID": fid_score,
                "IS_mean": is_mean,
                "IS_std": is_std,
                "Real_IS_mean": real_is_mean,
                "paired_DINOv2_cos": paired_dino_cos,
                "paired_VGG_dist": vgg_dist,
            },
            "pillar2_rdc": {
                "gen": rdc_gen,
                "real_oracle": rdc_real,
            },
            "pillar2_oda": {
                "vs_gt_label2": oda_vs_gt,
                "vs_real_pseudo_oracle": oda_vs_real,
                "real_oracle_vs_gt": ref["oda_oracle_vs_gt"],
            },
        }

    # --------------------------------------------------------------------------
    # Pillar 3: Multi-Seed Consistency & Disentanglement Ratio (on 8 Holdout RPCs)
    # --------------------------------------------------------------------------
    def evaluate_multiseed_consistency(
        self,
        sample_ids: Sequence[str],
        seed_img_paths: Dict[int, List[str]],
        radar_occ_masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates Cross-Seed Depth L1/Std, Cross-Seed BBox IoU Agreement,
        Conditional Perceptual Diversity, and Disentanglement Ratio (DR) across multiple seeds.
        """
        seeds = sorted(seed_img_paths.keys())
        if len(seeds) < 2:
            return {}

        # 1. Depth maps per seed
        depths_by_seed: Dict[int, List[np.ndarray]] = {}
        for s in seeds:
            dms = self.predict_depth_maps(seed_img_paths[s], out_size=(384, 512), desc=f"Seed {s} Depth")
            # Per-frame min-max normalize disparity to [0, 1] for scale-free structural variance
            norm_dms = []
            for dm in dms:
                dmin, dmax = float(dm.min()), float(dm.max())
                norm_dms.append((dm - dmin) / max(dmax - dmin, 1e-6))
            depths_by_seed[s] = norm_dms

        # 2. Detections per seed
        dets_by_seed: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        for s in seeds:
            dets_by_seed[s] = self.run_object_detector(
                sample_ids, seed_img_paths[s], score_min=0.35, desc=f"Seed {s} Det"
            )

        # 3. Pairwise VGG perceptual diversity across seeds
        vgg = VGGPerceptualExtractor().to(self.device)
        tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
        imgs_by_seed: Dict[int, torch.Tensor] = {}
        rgb_np_by_seed: Dict[int, List[np.ndarray]] = {}
        for s in seeds:
            pils = self._load_pil_list(seed_img_paths[s])
            imgs_by_seed[s] = torch.stack([tf(im) for im in pils], dim=0).to(self.device)
            rgb_np_by_seed[s] = [
                np.asarray(im.resize((512, 384), Image.BICUBIC), dtype=np.float32) / 255.0 for im in pils
            ]

        pair_vgg_dists: List[float] = []
        pair_depth_l1: List[float] = []
        pair_bbox_ious: List[float] = []

        for idx_a in range(len(seeds)):
            for idx_b in range(idx_a + 1, len(seeds)):
                sa, sb = seeds[idx_a], seeds[idx_b]
                d_vgg = vgg.distance(imgs_by_seed[sa], imgs_by_seed[sb]).cpu().numpy()
                pair_vgg_dists.extend(d_vgg.tolist())

                for i, fid in enumerate(sample_ids):
                    pair_depth_l1.append(float(np.mean(np.abs(depths_by_seed[sa][i] - depths_by_seed[sb][i]))))
                    da = dets_by_seed[sa].get(fid, [])
                    db = dets_by_seed[sb].get(fid, [])
                    if da and db:
                        ba = np.array([d["bbox"] for d in da], dtype=np.float32)
                        bb = np.array([d["bbox"] for d in db], dtype=np.float32)
                        iou_m = _box_iou_matrix(ba, bb)
                        # Symmetric best-match IoU
                        best_ab = iou_m.max(axis=1)
                        best_ba = iou_m.max(axis=0)
                        pair_bbox_ious.append(float(0.5 * (best_ab.mean() + best_ba.mean())))
                    elif not da and not db:
                        pair_bbox_ious.append(1.0)
                    else:
                        pair_bbox_ious.append(0.0)

        del vgg
        self._clear_cuda()

        # Cross-seed Depth Std & Disentanglement Ratio (DR)
        depth_stds: List[float] = []
        dr_values: List[float] = []
        for i, fid in enumerate(sample_ids):
            d_stack = np.stack([depths_by_seed[s][i] for s in seeds], axis=0)  # (K, H, W)
            rgb_stack = np.stack([rgb_np_by_seed[s][i] for s in seeds], axis=0)  # (K, H, W, 3)
            depth_var = np.var(d_stack, axis=0)
            depth_stds.append(float(np.mean(np.sqrt(depth_var))))
            rgb_var = np.mean(np.var(rgb_stack, axis=0), axis=-1)  # (H, W)

            if radar_occ_masks and fid in radar_occ_masks:
                occ = radar_occ_masks[fid].astype(bool)
                if occ.shape != depth_var.shape:
                    occ_img = Image.fromarray((occ.astype(np.uint8) * 255)).resize((512, 384), Image.NEAREST)
                    occ = np.asarray(occ_img) > 127
                if np.any(occ) and np.any(~occ):
                    var_empty = float(np.mean(rgb_var[~occ]))
                    var_struct = float(np.mean(depth_var[occ]))
                    dr_values.append(var_empty / (var_struct + 1e-4))
            else:
                dr_values.append(float(np.mean(rgb_var)) / (float(np.mean(depth_var)) + 1e-4))

        return {
            "seeds": seeds,
            "num_samples": len(sample_ids),
            "cross_seed_depth_l1": float(np.mean(pair_depth_l1)),
            "cross_seed_depth_std": float(np.mean(depth_stds)),
            "cross_seed_bbox_iou": float(np.mean(pair_bbox_ious)) if pair_bbox_ious else 0.0,
            "conditional_vgg_diversity": float(np.mean(pair_vgg_dists)),
            "disentanglement_ratio": float(np.mean(dr_values)) if dr_values else 0.0,
        }

    # --------------------------------------------------------------------------
    # Pillar 5: 4-Panel Diagnostic Visual Sheets
    # --------------------------------------------------------------------------
    def generate_diagnostic_sheets(
        self,
        sample_ids: Sequence[str],
        cond_rgb_vis: Dict[str, np.ndarray],
        gen_img_paths: Sequence[str],
        out_dir: str,
    ) -> str:
        """
        Generates 4-panel diagnostic sheets per sample + combined summary sheet:
          [1: 2D Radar Condition | 2: Real CAM + RPC Overlay | 3: Gen CAM + RPC Overlay + Det BBox | 4: Depth Diff Map]
        """
        os.makedirs(out_dir, exist_ok=True)
        real_paths = [os.path.join(self.paths["image_dir"], f"{fid}.png") for fid in sample_ids]

        real_depths = self.predict_depth_maps(real_paths, out_size=(384, 512), desc="Diag Real Depth")
        gen_depths = self.predict_depth_maps(gen_img_paths, out_size=(384, 512), desc="Diag Gen Depth")
        gen_dets = self.run_object_detector(sample_ids, gen_img_paths, score_min=0.35, desc="Diag Gen Det")

        panel_h, panel_w = 384, 512
        all_rows = []
        for idx, fid in enumerate(sample_ids):
            # Panel 1: 2D Radar condition RGB visualization
            c_arr = cond_rgb_vis[fid]
            p1 = np.asarray(Image.fromarray(c_arr).resize((panel_w, panel_h), Image.NEAREST))

            # Project 4D radar points onto (panel_w, panel_h) for overlay
            pts = load_radar_point_cloud(os.path.join(self.paths["velodyne_dir"], f"{fid}.bin"))
            calib = self._get_calib(fid)
            pts_cam, u_raw, v_raw = transform_radar_to_camera_points(pts, calib)
            in_b = (u_raw >= 0) & (u_raw < TJ4D_RAW_WIDTH) & (v_raw >= 0) & (v_raw < TJ4D_RAW_HEIGHT)
            u_p = np.clip((u_raw[in_b] * (panel_w / float(TJ4D_RAW_WIDTH))).astype(np.int32), 0, panel_w - 1)
            v_p = np.clip((v_raw[in_b] * (panel_h / float(TJ4D_RAW_HEIGHT))).astype(np.int32), 0, panel_h - 1)
            z_p = pts_cam[in_b, 2]

            # Depth color palette (close=red/yellow, far=cyan/blue)
            z_norm = np.clip(1.0 - np.log1p(z_p) / np.log1p(120.0), 0.0, 1.0)
            cmap = plt.get_cmap("turbo")
            pt_colors = (cmap(z_norm)[:, :3] * 255).astype(np.uint8)

            def _overlay_pts(base_img: Image.Image) -> Image.Image:
                arr = np.asarray(base_img.resize((panel_w, panel_h), Image.BICUBIC)).copy()
                for uu, vv, col in zip(u_p, v_p, pt_colors):
                    y0, y1 = max(0, vv - 1), min(panel_h, vv + 2)
                    x0, x1 = max(0, uu - 1), min(panel_w, uu + 2)
                    arr[y0:y1, x0:x1] = col
                return Image.fromarray(arr)

            # Panel 2: Real CAM + RPC Overlay
            with Image.open(real_paths[idx]) as r_im:
                p2_img = _overlay_pts(r_im.convert("RGB"))

            # Panel 3: Gen CAM + RPC Overlay + Detected BBoxes
            with Image.open(gen_img_paths[idx]) as g_im:
                p3_img = _overlay_pts(g_im.convert("RGB"))
            draw = ImageDraw.Draw(p3_img)
            sx = panel_w / float(TJ4D_RAW_WIDTH)
            sy = panel_h / float(TJ4D_RAW_HEIGHT)
            for det in gen_dets.get(fid, []):
                bx1, by1, bx2, by2 = det["bbox"]
                draw.rectangle([bx1 * sx, by1 * sy, bx2 * sx, by2 * sy], outline=(0, 255, 80), width=2)

            # Panel 4: Normalized Depth Anything V2 Abs Diff heatmap
            rd = real_depths[idx]
            gd = gen_depths[idx]
            rd_n = (rd - rd.min()) / max(float(rd.max() - rd.min()), 1e-6)
            gd_n = (gd - gd.min()) / max(float(gd.max() - gd.min()), 1e-6)
            diff = np.clip(np.abs(rd_n - gd_n) * 2.0, 0.0, 1.0)
            p4 = (plt.get_cmap("magma")(diff)[:, :, :3] * 255).astype(np.uint8)

            row = np.concatenate([p1, np.asarray(p2_img), np.asarray(p3_img), p4], axis=1)
            Image.fromarray(row).save(os.path.join(out_dir, f"{fid}_4panel.png"))
            all_rows.append(row)

        summary_path = os.path.join(out_dir, "summary_4panel_all8.png")
        if all_rows:
            Image.fromarray(np.concatenate(all_rows, axis=0)).save(summary_path)
        return summary_path
