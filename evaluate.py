"""
Standalone E-Core Evaluation Runner for Diffusion_4DR checkpoints.

Generates CAM images strictly from 4D Radar Point Clouds (RPC-Only, No LiDAR) on:
  - Holdout split (`seq 05` & `seq 37`, all 371 frames — never seen in train/val)
  - Validation split (strided 500 frames or full 1,669 frames across 9 sequences)
  - 8 isolated Holdout samples (`dataset/samples/`) for Multi-Seed Consistency & 4-Panel Diagnostic Sheets
  - Optional Counterfactual Perturbation Sensitivity Test (Object Deletion & Horizontal Shift)

Usage:
  .venv/bin/python evaluate.py --checkpoint outputs/sd15_controlnet/phase0_baseline/checkpoint-best \
      --exp-name phase0_baseline --config config.yaml
"""

import argparse
import copy
import gc
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.dataset import (
    TJ4D_RAW_HEIGHT,
    TJ4D_RAW_WIDTH,
    accumulate_multiframe_radar,
    build_tj4d_splits,
    extract_global_3d_radar_features,
    get_default_calib_for_frame,
    load_kitti_calib,
    load_radar_point_cloud,
    load_sample_conditions,
    project_radar_to_2d,
    radar_to_condition_tensor,
    resolve_tj4d_paths,
)
from src.evaluator import (
    ECoreEvaluator,
    load_cleaned_gt_boxes,
    resolve_label2_dir,
    transform_radar_to_camera_points,
)
from src.models import get_model
from src.trainer import FlexibleEMAModel, deep_update


def get_holdout_frame_ids(data_dir: str, holdout_sequences: List[str]) -> List[str]:
    paths = resolve_tj4d_paths(data_dir)
    h_set = {str(s).zfill(2) for s in holdout_sequences}
    velo_set = {os.path.splitext(f)[0] for f in os.listdir(paths["velodyne_dir"]) if f.endswith(".bin")}
    calib_set = {os.path.splitext(f)[0] for f in os.listdir(paths["calib_dir"]) if f.endswith(".txt")}
    img_set = {os.path.splitext(f)[0] for f in os.listdir(paths["image_dir"]) if f.endswith(".png")}
    paired = velo_set & calib_set & img_set
    return sorted(fid for fid in paired if fid[:2] in h_set)


def _condition_to_rgb_vis(cond_tensor: torch.Tensor) -> np.ndarray:
    """Converts a (C, H, W) float condition tensor in [0, 1] to (H, W, 3) uint8 visualization."""
    c3 = cond_tensor[:3].detach().cpu().float().clamp(0.0, 1.0)
    return (c3.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def load_trained_model(
    config: Dict[str, Any],
    checkpoint_dir: str,
    device: torch.device,
):
    hw_cfg = config.get("hardware", {})
    weight_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and hw_cfg.get("mixed_precision", "bf16") == "bf16")
        else torch.float32
    )
    # Never load training-only cycle-consistency teacher backbones during inference/eval
    eval_cfg = copy.deepcopy(config)
    eval_cfg.setdefault("training", {})["use_cycle_loss"] = False
    model = get_model(eval_cfg["model"]["backbone"], eval_cfg["model"]["encoder"], eval_cfg)
    model.cast_frozen_to(device, weight_dtype)

    cn_dtype = weight_dtype if (device.type == "cuda" and hw_cfg.get("bf16_weights", False)) else torch.float32
    model.controlnet.to(device=device, dtype=cn_dtype)
    model.physics_adapter.to(device=device, dtype=cn_dtype)
    if hasattr(model, "domain_prompt_delta") and model.domain_prompt_delta is not None:
        model.domain_prompt_delta.data = model.domain_prompt_delta.data.to(device=device, dtype=cn_dtype)
    if getattr(model, "global_3d_encoder", None) is not None:
        model.global_3d_encoder.to(device=device, dtype=cn_dtype)

    if hw_cfg.get("enable_sdpa", True):
        from diffusers.models.attention_processor import AttnProcessor2_0
        model.unet.set_attn_processor(AttnProcessor2_0())
        model.controlnet.set_attn_processor(AttnProcessor2_0())

    ema_path = os.path.join(checkpoint_dir, "ema_model.bin")
    cn_path = os.path.join(checkpoint_dir, "controlnet")
    pa_path = os.path.join(checkpoint_dir, "physics_adapter.pt")
    dp_path = os.path.join(checkpoint_dir, "domain_prompt.pt")
    g3d_path = os.path.join(checkpoint_dir, "global_3d_encoder.pt")

    if os.path.isfile(ema_path):
        ema_model = FlexibleEMAModel(model.get_trainable_parameters(), on_cpu=True)
        ema_model.load_state_dict(torch.load(ema_path, map_location="cpu"))
        ema_model.copy_to(model.get_trainable_parameters())
        print(f"[Eval] Loaded EMA weights from '{ema_path}'")
    else:
        if os.path.isdir(cn_path):
            from diffusers import ControlNetModel
            model.controlnet = ControlNetModel.from_pretrained(cn_path).to(device=device, dtype=cn_dtype)
        if os.path.isfile(pa_path):
            model.physics_adapter.load_state_dict(torch.load(pa_path, map_location="cpu"))
        if os.path.isfile(dp_path) and hasattr(model, "domain_prompt_delta") and model.domain_prompt_delta is not None:
            model.domain_prompt_delta.data.copy_(torch.load(dp_path, map_location="cpu").to(device=device, dtype=cn_dtype))
        if os.path.isfile(g3d_path) and getattr(model, "global_3d_encoder", None) is not None:
            model.global_3d_encoder.load_state_dict(torch.load(g3d_path, map_location="cpu"))
        print(f"[Eval] Loaded raw weights from '{checkpoint_dir}'")

    model.eval()
    return model


@torch.inference_mode()
def generate_frames_to_dir(
    model,
    frame_ids: List[str],
    data_dir: str,
    proj_params: Dict[str, Any],
    out_dir: str,
    device: torch.device,
    batch_size: int = 8,
    num_inference_steps: int = 25,
    guidance_scale: float = 1.0,
    cfg_rescale: float = 0.0,
    scheduler_type: str = "ddim",
    seed: int = 42,
    overwrite: bool = False,
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = resolve_tj4d_paths(data_dir)
    calib_cache: Dict[str, Dict[str, np.ndarray]] = {}
    out_paths = [os.path.join(out_dir, f"{fid}.png") for fid in frame_ids]

    missing_indices = [i for i, p in enumerate(out_paths) if overwrite or not os.path.isfile(p)]
    if not missing_indices:
        return out_paths

    # Check if generate() accepts guidance_scale / scheduler_type
    import inspect
    gen_sig = inspect.signature(model.generate).parameters

    use_3d = getattr(model, "global_3d_encoder", None) is not None
    max_3d_points = int(proj_params.get("max_3d_points", 2048))
    multiframe_k = int(proj_params.get("multiframe_k", 0))
    target_res = int(proj_params.get("target_res", 512))
    for b_start in tqdm(range(0, len(missing_indices), batch_size), desc=f"Generating -> {os.path.basename(out_dir)}"):
        b_idxs = missing_indices[b_start : b_start + batch_size]
        cond_list = []
        pts3d_list, mask3d_list, stats3d_list = [], [], []
        for idx in b_idxs:
            fid = frame_ids[idx]
            seq = fid[:2]
            if seq not in calib_cache:
                calib_cache[seq] = load_kitti_calib(os.path.join(paths["calib_dir"], f"{fid}.txt"))
            if multiframe_k > 0:
                pts, dt_norm = accumulate_multiframe_radar(fid, paths["velodyne_dir"], num_past_frames=multiframe_k)
            else:
                pts = load_radar_point_cloud(os.path.join(paths["velodyne_dir"], f"{fid}.bin"))
                dt_norm = None
            cond_t = radar_to_condition_tensor(
                pts, calib=calib_cache[seq], target_res=target_res, proj_params=proj_params, dt_norm=dt_norm
            )
            cond_list.append(cond_t)
            if use_3d:
                p3, m3, s3 = extract_global_3d_radar_features(
                    pts, max_points=max_3d_points, proj_params=proj_params, dt_norm=dt_norm, random_subsample=False
                )
                pts3d_list.append(p3)
                mask3d_list.append(m3)
                stats3d_list.append(s3)
        cond_batch = torch.stack(cond_list, dim=0).to(device)

        gen_kwargs: Dict[str, Any] = {
            "num_inference_steps": num_inference_steps,
            "seed": seed + b_start,
            "use_ddim": (scheduler_type == "ddim"),
        }
        if "guidance_scale" in gen_sig:
            gen_kwargs["guidance_scale"] = guidance_scale
        if "cfg_rescale" in gen_sig:
            gen_kwargs["cfg_rescale"] = cfg_rescale
        if "scheduler_type" in gen_sig:
            gen_kwargs["scheduler_type"] = scheduler_type
        if use_3d and "radar_points" in gen_sig:
            gen_kwargs["radar_points"] = torch.stack(pts3d_list, dim=0).to(device)
            gen_kwargs["radar_mask"] = torch.stack(mask3d_list, dim=0).to(device)
            gen_kwargs["radar_stats"] = torch.stack(stats3d_list, dim=0).to(device)

        gen_imgs = model.generate(cond_batch, **gen_kwargs).cpu()
        for local_i, global_idx in enumerate(b_idxs):
            save_image(gen_imgs[local_i], out_paths[global_idx])

    return out_paths


@torch.inference_mode()
def run_counterfactual_test(
    model,
    evaluator: ECoreEvaluator,
    sample_ids: List[str],
    data_dir: str,
    proj_params: Dict[str, Any],
    out_dir: str,
    device: torch.device,
    num_inference_steps: int = 25,
    guidance_scale: float = 1.0,
    cfg_rescale: float = 0.0,
    scheduler_type: str = "ddim",
) -> Dict[str, Any]:
    """
    Pillar 3 Counterfactual Perturbation Sensitivity Test (ENHANCEMENT.md Sec. 6.1):
      - Object Deletion Test: remove radar points inside the largest radar-occupied Car GT box,
        regenerate with the EXACT same seed, and measure detector confidence drop at that BBox.
      - Object Horizontal Shift Test: shift that vehicle's radar cluster horizontally by +60 px
        (in raw 1280px coords) by translating its 3D camera X coordinate, regenerate with the same
        seed, and measure center shift tracking error (px).
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = resolve_tj4d_paths(data_dir)
    label2_dir = resolve_label2_dir(data_dir)
    import inspect
    gen_sig = inspect.signature(model.generate).parameters
    target_res = int(proj_params.get("target_res", 512))

    gen_kwargs_base: Dict[str, Any] = {
        "num_inference_steps": num_inference_steps,
        "use_ddim": (scheduler_type == "ddim"),
    }
    if "guidance_scale" in gen_sig:
        gen_kwargs_base["guidance_scale"] = guidance_scale
    if "cfg_rescale" in gen_sig:
        gen_kwargs_base["cfg_rescale"] = cfg_rescale
    if "scheduler_type" in gen_sig:
        gen_kwargs_base["scheduler_type"] = scheduler_type

    orig_paths, del_paths, shift_paths = [], [], []
    target_meta = []
    shift_px = 60.0

    for fid in sample_ids:
        pts = load_radar_point_cloud(os.path.join(paths["velodyne_dir"], f"{fid}.bin"))
        calib = load_kitti_calib(os.path.join(paths["calib_dir"], f"{fid}.txt"))
        pts_cam, u_raw, v_raw = transform_radar_to_camera_points(pts, calib)
        gts = load_cleaned_gt_boxes(os.path.join(label2_dir, f"{fid}.txt"))

        # Select the best Car/Truck box with >= 5 radar points and room to shift +60px inside image
        best_gt = None
        best_mask = None
        best_count = 0
        for g in gts:
            if g["class"] not in ("Car", "Truck"):
                continue
            x1, y1, x2, y2 = g["bbox"]
            if x2 + shift_px > TJ4D_RAW_WIDTH - 20 or (x2 - x1) < 40:
                continue
            # Identify radar points projecting into this 2D bbox and near its 3D depth
            gz = g["loc_3d"][2]
            xyz_h = np.hstack([pts[:, :3].astype(np.float64), np.ones((pts.shape[0], 1))])
            pc = ((calib["R0_rect"] @ calib["Tr_velo_to_cam"]) @ xyz_h.T).T
            z_all = pc[:, 2]
            in_f = z_all > 0.1
            u_all = np.full(pts.shape[0], -1.0)
            v_all = np.full(pts.shape[0], -1.0)
            proj = (calib["P2"] @ pc[in_f].T).T
            u_all[in_f] = proj[:, 0] / proj[:, 2]
            v_all[in_f] = proj[:, 1] / proj[:, 2]

            m = (
                in_f
                & (u_all >= x1)
                & (u_all <= x2)
                & (v_all >= y1)
                & (v_all <= y2)
                & (np.abs(z_all - gz) <= 6.0)
            )
            cnt = int(np.sum(m))
            if cnt > best_count and cnt >= 5:
                best_count = cnt
                best_gt = g
                best_mask = m

        if best_gt is None or best_mask is None:
            continue

        pts_del = pts[~best_mask].copy()
        pts_shift = pts.copy()
        # Shift cluster horizontally by +shift_px in image u => dx_cam = shift_px * z_cam / fx
        # In TJ4D radar coords, camera +X corresponds roughly to radar -Y (Tr[0,1] ≈ -1)
        fx = float(calib["P2"][0, 0])
        dx_cam = shift_px * float(best_gt["loc_3d"][2]) / fx
        # Exact inverse transform of [dx_cam, 0, 0] back into radar coordinates
        R_r2c = (calib["R0_rect"] @ calib["Tr_velo_to_cam"])[:3, :3]
        delta_radar = np.linalg.solve(R_r2c, np.array([dx_cam, 0.0, 0.0], dtype=np.float64))
        pts_shift[best_mask, 0] += float(delta_radar[0])
        pts_shift[best_mask, 1] += float(delta_radar[1])
        pts_shift[best_mask, 2] += float(delta_radar[2])

        c_orig = radar_to_condition_tensor(pts, calib, target_res=target_res, proj_params=proj_params)
        c_del = radar_to_condition_tensor(pts_del, calib, target_res=target_res, proj_params=proj_params)
        c_shf = radar_to_condition_tensor(pts_shift, calib, target_res=target_res, proj_params=proj_params)

        cond_3 = torch.stack([c_orig, c_del, c_shf], dim=0).to(device)
        use_3d_cf = getattr(model, "global_3d_encoder", None) is not None and "radar_points" in gen_sig
        max_3d_cf = int(proj_params.get("max_3d_points", 2048))
        pts_versions = [pts, pts_del, pts_shift]
        # Use IDENTICAL initial noise latent for all 3 versions (true counterfactual!)
        gen_3 = []
        for k in range(3):
            cf_kw = dict(gen_kwargs_base)
            if use_3d_cf:
                p3, m3, s3 = extract_global_3d_radar_features(
                    pts_versions[k], max_points=max_3d_cf, proj_params=proj_params, random_subsample=False
                )
                cf_kw["radar_points"] = p3.unsqueeze(0).to(device)
                cf_kw["radar_mask"] = m3.unsqueeze(0).to(device)
                cf_kw["radar_stats"] = s3.unsqueeze(0).to(device)
            img_k = model.generate(cond_3[k : k + 1], seed=2026, **cf_kw).cpu()[0]
            gen_3.append(img_k)

        p_o = os.path.join(out_dir, f"{fid}_orig.png")
        p_d = os.path.join(out_dir, f"{fid}_del.png")
        p_s = os.path.join(out_dir, f"{fid}_shift.png")
        save_image(gen_3[0], p_o)
        save_image(gen_3[1], p_d)
        save_image(gen_3[2], p_s)
        orig_paths.append(p_o)
        del_paths.append(p_d)
        shift_paths.append(p_s)
        target_meta.append({"fid": fid, "gt": best_gt, "deleted_pts": best_count})

    if not target_meta:
        return {}

    fids = [m["fid"] for m in target_meta]
    det_o = evaluator.run_object_detector(fids, orig_paths, score_min=0.05, desc="CF Orig Det")
    det_d = evaluator.run_object_detector(fids, del_paths, score_min=0.05, desc="CF Del Det")
    det_s = evaluator.run_object_detector(fids, shift_paths, score_min=0.05, desc="CF Shift Det")

    from src.evaluator import _box_iou_matrix

    del_drops = []
    shift_errors = []
    for m in target_meta:
        fid = m["fid"]
        gt_box = np.array([m["gt"]["bbox"]], dtype=np.float32)

        def _best_score_and_cx(dets_list, ref_box):
            veh = [d for d in dets_list if d["class"] in ("Car", "Truck")]
            if not veh:
                return 0.0, None
            boxes = np.array([d["bbox"] for d in veh], dtype=np.float32)
            ious = _box_iou_matrix(ref_box, boxes)[0]
            j = int(np.argmax(ious))
            if ious[j] < 0.25:
                return 0.0, None
            b = boxes[j]
            return float(veh[j]["score"]), float(0.5 * (b[0] + b[2]))

        sc_o, cx_o = _best_score_and_cx(det_o.get(fid, []), gt_box)
        sc_d, _ = _best_score_and_cx(det_d.get(fid, []), gt_box)
        if sc_o >= 0.35:
            del_drops.append(float((sc_o - sc_d) / max(sc_o, 1e-6)))
            shifted_ref = gt_box.copy()
            shifted_ref[0, 0] += shift_px
            shifted_ref[0, 2] += shift_px
            sc_s, cx_s = _best_score_and_cx(det_s.get(fid, []), shifted_ref)
            if cx_o is not None and cx_s is not None:
                actual_shift = cx_s - cx_o
                shift_errors.append(abs(actual_shift - shift_px))

    return {
        "tested_frames": len(target_meta),
        "detected_orig_targets": len(del_drops),
        "deletion_confidence_drop_rate": float(np.mean(del_drops)) if del_drops else float("nan"),
        "shift_tracking_error_px": float(np.mean(shift_errors)) if shift_errors else float("nan"),
        "shift_applied_px": shift_px,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="E-Core Multi-Pillar Evaluator for Diffusion_4DR")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint dir (omit for --oracle-only).")
    parser.add_argument("--exp-name", type=str, required=True, help="Experiment identifier for output dir.")
    parser.add_argument("--oracle-only", action="store_true", help="Only build & print Real CAM Oracle baselines.")
    parser.add_argument("--val-samples", type=int, default=500, help="Number of strided Val frames (0=skip, -1=all 1669).")
    parser.add_argument("--holdout-samples", type=int, default=-1, help="Number of Holdout frames (-1=all 371).")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument("--num-inference-steps", type=int, default=None, help="Override sampling steps.")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override Control-CFG guidance scale.")
    parser.add_argument("--cfg-rescale", type=float, default=None, help="Override CFG rescale factor.")
    parser.add_argument("--scheduler-type", type=str, default=None, help="Override scheduler: ddim or dpm_solver.")
    parser.add_argument("--run-counterfactual", action="store_true", help="Run Pillar 3 counterfactual perturbation test.")
    parser.add_argument("--overwrite-gen", action="store_true", help="Regenerate images even if cached on disk.")
    parser.add_argument("--config-override-json", type=str, default=None, help="Optional JSON string to override config.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.config_override_json:
        deep_update(config, json.loads(args.config_override_json))

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    data_dir = data_cfg.get("data_dir", "dataset")
    holdout_seqs = data_cfg.get("holdout_sequences", ["05", "37"])

    proj_params = dict(data_cfg.get("projection", {}) or {})
    proj_params["raw_width"] = data_cfg.get("rgb_raw_width", TJ4D_RAW_WIDTH)
    proj_params["raw_height"] = data_cfg.get("rgb_raw_height", TJ4D_RAW_HEIGHT)
    proj_params["target_res"] = data_cfg.get("rgb_target_resolution", 512)
    if "rgb_target_width" in data_cfg:
        proj_params["target_width"] = int(data_cfg["rgb_target_width"])
    if "rgb_target_height" in data_cfg:
        proj_params["target_height"] = int(data_cfg["rgb_target_height"])
    proj_params["multiframe_k"] = int(data_cfg.get("multiframe_k", 0))
    proj_params["max_3d_points"] = int(data_cfg.get("max_3d_points", 2048))

    _, val_all, _ = build_tj4d_splits(
        data_dir=data_dir,
        holdout_sequences=holdout_seqs,
    )
    holdout_all = get_holdout_frame_ids(data_dir, holdout_seqs)

    def _stride_select(ids: List[str], cap: int) -> List[str]:
        if cap < 0 or cap >= len(ids):
            return list(ids)
        if cap == 0:
            return []
        idxs = np.linspace(0, len(ids) - 1, cap, dtype=int)
        return [ids[i] for i in idxs]

    val_ids = _stride_select(val_all, args.val_samples)
    holdout_ids = _stride_select(holdout_all, args.holdout_samples)
    val_tag = f"val_{len(val_ids)}"
    holdout_tag = f"holdout_{len(holdout_ids)}"

    evaluator = ECoreEvaluator(data_dir=data_dir, device="cuda", batch_size=16)
    eval_out_dir = os.path.join(config["model"].get("output_dir", "outputs"), "eval", args.exp_name)
    os.makedirs(eval_out_dir, exist_ok=True)

    if args.oracle_only:
        summary: Dict[str, Any] = {"exp_name": args.exp_name, "mode": "real_oracle"}
        if holdout_ids:
            ref_h = evaluator.get_or_build_real_reference(holdout_tag, holdout_ids)
            summary[holdout_tag] = {
                "rdc_oracle": ref_h["rdc_oracle"],
                "oda_oracle_vs_gt": ref_h["oda_oracle_vs_gt"],
            }
        if val_ids:
            ref_v = evaluator.get_or_build_real_reference(val_tag, val_ids)
            summary[val_tag] = {
                "rdc_oracle": ref_v["rdc_oracle"],
                "oda_oracle_vs_gt": ref_v["oda_oracle_vs_gt"],
            }
        out_json = os.path.join(eval_out_dir, "metrics.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return

    assert args.checkpoint, "--checkpoint is required unless --oracle-only is passed."
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(config, args.checkpoint, device)

    num_steps = int(args.num_inference_steps or train_cfg.get("num_inference_steps", 25))
    guidance_scale = float(
        args.guidance_scale if args.guidance_scale is not None else train_cfg.get("guidance_scale", 1.0)
    )
    cfg_rescale = float(
        args.cfg_rescale if args.cfg_rescale is not None else train_cfg.get("cfg_rescale", 0.0)
    )
    scheduler_type = str(args.scheduler_type or train_cfg.get("scheduler_type", "ddim"))

    # 1. Generate Holdout & Val frames
    holdout_gen_paths = []
    if holdout_ids:
        holdout_gen_paths = generate_frames_to_dir(
            model=model,
            frame_ids=holdout_ids,
            data_dir=data_dir,
            proj_params=proj_params,
            out_dir=os.path.join(eval_out_dir, f"gen_{holdout_tag}"),
            device=device,
            batch_size=args.batch_size,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            cfg_rescale=cfg_rescale,
            scheduler_type=scheduler_type,
            seed=42,
            overwrite=args.overwrite_gen,
        )

    val_gen_paths = []
    if val_ids:
        val_gen_paths = generate_frames_to_dir(
            model=model,
            frame_ids=val_ids,
            data_dir=data_dir,
            proj_params=proj_params,
            out_dir=os.path.join(eval_out_dir, f"gen_{val_tag}"),
            device=device,
            batch_size=args.batch_size,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            cfg_rescale=cfg_rescale,
            scheduler_type=scheduler_type,
            seed=1000,
            overwrite=args.overwrite_gen,
        )

    # 2. Generate 8 Holdout Samples across multiple seeds for Pillar 3 & Pillar 5
    use_3d_model = getattr(model, "global_3d_encoder", None) is not None
    max_3d_pts = int(data_cfg.get("max_3d_points", 2048))
    mf_k = int(data_cfg.get("multiframe_k", 0))
    if use_3d_model:
        sample_ids, sample_conds, sample_pts3d, sample_mask3d, sample_stats3d = load_sample_conditions(
            samples_dir=os.path.join(data_dir, "samples"),
            target_res=int(proj_params.get("target_res", 512)),
            proj_params=proj_params,
            max_samples=8,
            return_3d=True,
            max_3d_points=max_3d_pts,
            multiframe_k=mf_k,
            data_dir=data_dir,
        )
    else:
        sample_ids, sample_conds = load_sample_conditions(
            samples_dir=os.path.join(data_dir, "samples"),
            target_res=int(proj_params.get("target_res", 512)),
            proj_params=proj_params,
            max_samples=8,
            multiframe_k=mf_k,
            data_dir=data_dir,
        )
        sample_pts3d = sample_mask3d = sample_stats3d = None
    seeds = list(train_cfg.get("consistency_seeds", [42, 123, 777]))
    seed_img_paths: Dict[int, List[str]] = {}
    cond_rgb_vis: Dict[str, np.ndarray] = {}
    radar_occ_masks: Dict[str, np.ndarray] = {}
    for i, fid in enumerate(sample_ids):
        cond_rgb_vis[fid] = _condition_to_rgb_vis(sample_conds[i])
        if sample_conds.shape[1] >= 8:
            # Phase 2 S2 8ch: Ch 4 is Splat_Confidence
            occ = sample_conds[i, 4] > 0.004
        elif sample_conds.shape[1] == 6:
            # Phase 1 S1 6ch: Ch 3 is Splat_Confidence
            occ = sample_conds[i, 3] > 0.004
        else:
            occ = (sample_conds[i, 0] > 0.01) | (sample_conds[i, 1] > 0.01)
        radar_occ_masks[fid] = occ.cpu().numpy()

    import inspect
    gen_sig = inspect.signature(model.generate).parameters
    ms_dir = os.path.join(eval_out_dir, "multiseed_samples")
    os.makedirs(ms_dir, exist_ok=True)
    for s in seeds:
        s_paths = []
        gen_kwargs: Dict[str, Any] = {
            "num_inference_steps": num_steps,
            "seed": int(s),
            "use_ddim": (scheduler_type == "ddim"),
        }
        if "guidance_scale" in gen_sig:
            gen_kwargs["guidance_scale"] = guidance_scale
        if "cfg_rescale" in gen_sig:
            gen_kwargs["cfg_rescale"] = cfg_rescale
        if "scheduler_type" in gen_sig:
            gen_kwargs["scheduler_type"] = scheduler_type

        imgs_list = []
        for idx_s in range(0, len(sample_ids), args.batch_size):
            idx_e = idx_s + args.batch_size
            chunk = sample_conds[idx_s:idx_e].to(device)
            gen_kwargs["seed"] = int(s) + idx_s
            if use_3d_model and "radar_points" in gen_sig:
                gen_kwargs["radar_points"] = sample_pts3d[idx_s:idx_e].to(device)
                gen_kwargs["radar_mask"] = sample_mask3d[idx_s:idx_e].to(device)
                gen_kwargs["radar_stats"] = sample_stats3d[idx_s:idx_e].to(device)
            imgs_list.append(model.generate(chunk, **gen_kwargs).cpu())
        imgs_all = torch.cat(imgs_list, dim=0)
        for i, fid in enumerate(sample_ids):
            p = os.path.join(ms_dir, f"{fid}_seed{s}.png")
            save_image(imgs_all[i], p)
            s_paths.append(p)
        seed_img_paths[s] = s_paths

    # Optional Counterfactual Perturbation Test (needs generator still loaded)
    cf_results = {}
    if args.run_counterfactual and sample_ids:
        cf_results = run_counterfactual_test(
            model=model,
            evaluator=evaluator,
            sample_ids=sample_ids,
            data_dir=data_dir,
            proj_params=proj_params,
            out_dir=os.path.join(eval_out_dir, "counterfactual"),
            device=device,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            cfg_rescale=cfg_rescale,
            scheduler_type=scheduler_type,
        )

    # Free generator VRAM before running heavy evaluation backbones (CLIP/DINOv2/Depth/FRCNN)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {
        "exp_name": args.exp_name,
        "checkpoint": args.checkpoint,
        "inference": {
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "cfg_rescale": cfg_rescale,
            "scheduler_type": scheduler_type,
            "target_width": proj_params.get("target_width", proj_params.get("target_res", 512)),
            "target_height": proj_params.get("target_height", proj_params.get("target_res", 512)),
        },
    }

    if holdout_ids:
        results["holdout"] = evaluator.evaluate_generated_set(holdout_tag, holdout_ids, holdout_gen_paths)
    if val_ids:
        results["val"] = evaluator.evaluate_generated_set(val_tag, val_ids, val_gen_paths)
    if sample_ids:
        results["pillar3_multiseed"] = evaluator.evaluate_multiseed_consistency(
            sample_ids=sample_ids,
            seed_img_paths=seed_img_paths,
            radar_occ_masks=radar_occ_masks,
        )
        diag_path = evaluator.generate_diagnostic_sheets(
            sample_ids=sample_ids,
            cond_rgb_vis=cond_rgb_vis,
            gen_img_paths=seed_img_paths[seeds[0]],
            out_dir=os.path.join(eval_out_dir, "diagnostic_sheets"),
        )
        results["pillar5_diagnostic_summary"] = diag_path
    if cf_results:
        results["pillar3_counterfactual"] = cf_results

    out_json = os.path.join(eval_out_dir, "metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print(f"[E-Core Evaluation Complete] {args.exp_name} -> {out_json}")
    for split_k in ("holdout", "val"):
        if split_k not in results:
            continue
        r = results[split_k]
        p1 = r["pillar1_realism"]
        rdc = r["pillar2_rdc"]["gen"]
        oda_gt = r["pillar2_oda"]["vs_gt_label2"]
        oda_real = r["pillar2_oda"]["vs_real_pseudo_oracle"]
        print(
            f"  [{split_k.upper()} n={r['num_frames']}] "
            f"CMMD={p1['CMMD']:.4f} | FD-DINOv2={p1['FD_DINOv2']:.2f} | FID={p1['FID']:.2f} | "
            f"IS={p1['IS_mean']:.2f} | VGG={p1['paired_VGG_dist']:.4f} | DINO-Cos={p1['paired_DINOv2_cos']:.4f}"
        )
        if rdc:
            print(
                f"    RDC: rho={rdc['spearman_rho']:.4f} ({rdc.get('spearman_ratio_vs_real', 0)*100:.1f}% real) | "
                f"AbsRel={rdc['abs_rel']:.4f} | RMSE={rdc['rmse_m']:.2f}m | "
                f"d1={rdc['delta1']:.4f} ({rdc.get('delta1_ratio_vs_real', 0)*100:.1f}% real)"
            )
        print(
            f"    ODA vs GT: mAP50={oda_gt['mAP50']:.4f} | F1={oda_gt['f1']:.4f} | "
            f"Rec={oda_gt['recall']:.4f} | Prec={oda_gt['precision']:.4f} | CtrErr={oda_gt['mean_center_err_px']:.1f}px"
        )
        print(
            f"    ODA vs Real: mAP50={oda_real['mAP50']:.4f} | F1={oda_real['f1']:.4f} | "
            f"Rec={oda_real['recall']:.4f} | Prec={oda_real['precision']:.4f}"
        )
    if "pillar3_multiseed" in results:
        ms = results["pillar3_multiseed"]
        print(
            f"  [MULTI-SEED] DepthL1={ms['cross_seed_depth_l1']:.4f} | DepthStd={ms['cross_seed_depth_std']:.4f} | "
            f"BBoxIoU={ms['cross_seed_bbox_iou']:.4f} | VGGDiv={ms['conditional_vgg_diversity']:.4f} | "
            f"DR={ms['disentanglement_ratio']:.3f}"
        )
    if cf_results:
        print(
            f"  [COUNTERFACTUAL] DelDrop={cf_results['deletion_confidence_drop_rate']*100:.1f}% | "
            f"ShiftErr={cf_results['shift_tracking_error_px']:.1f}px (n={cf_results['detected_orig_targets']})"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
