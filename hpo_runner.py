import argparse
import concurrent.futures
import copy
import gc
import logging
import os
import shutil
import traceback

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import numpy as np
import optuna
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from src.dataset import (
    accumulate_multiframe_radar,
    build_tj4d_splits,
    load_kitti_calib,
    load_radar_point_cloud,
    project_radar_to_2d,
    project_radar_to_multichannel,
    resolve_target_hw,
    resolve_tj4d_paths,
)
from src.trainer import calculate_is_for_best_model, deep_update, train

# Setup logging for HPO
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def pre_process_conditions_2d(data_dir: str, config: dict, frame_ids=None) -> str:
    """
    Pre-projects TJ4DRadSet 4D Radar point clouds (.bin + 4D Radar calib .txt) into
    512x512 RGB 2D condition maps inside workspace-local `cache_dir` using parallel
    worker threads (leaving the original dataset directory untouched).
    """
    data_cfg = config.get("data", {})
    hw_cfg = config.get("hardware", {})
    cache_dir = data_cfg.get("cache_dir", os.path.join("cache", "conditions_2d"))
    os.makedirs(cache_dir, exist_ok=True)

    paths = resolve_tj4d_paths(data_dir)
    if frame_ids is None:
        train_ids, val_ids, _ = build_tj4d_splits(
            data_dir=data_dir,
            holdout_sequences=data_cfg.get("holdout_sequences"),
            splits_output_dir=data_cfg.get("splits_dir"),
            include_unlabeled_train_frames=bool(data_cfg.get("include_unlabeled_train_frames", False)),
        )
        frame_ids = train_ids + val_ids

    target_res = int(data_cfg.get("rgb_target_resolution", 512))
    proj_params = dict(data_cfg.get("projection", {}) or {})
    proj_params["raw_width"] = data_cfg.get("rgb_raw_width", 1280)
    proj_params["raw_height"] = data_cfg.get("rgb_raw_height", 960)
    proj_params["target_res"] = target_res
    if data_cfg.get("rgb_target_width") is not None:
        proj_params["target_width"] = int(data_cfg["rgb_target_width"])
    if data_cfg.get("rgb_target_height") is not None:
        proj_params["target_height"] = int(data_cfg["rgb_target_height"])

    splatting_mode = str(proj_params.get("splatting_mode", "normalized_float"))
    multiframe_k = int(data_cfg.get("multiframe_k", 0))
    target_h, target_w = resolve_target_hw(target_res, proj_params)
    ext = "png" if splatting_mode == "legacy" else "npz"

    missing = [fid for fid in frame_ids if not os.path.isfile(os.path.join(cache_dir, f"{fid}.{ext}"))]
    if not missing:
        logger.info(
            f"2D Radar condition cache ready: {len(frame_ids)} frames ({target_w}x{target_h}, {splatting_mode}) in '{cache_dir}'."
        )
        return cache_dir

    # Pre-load per-sequence calibrations upfront (read-only dict for thread safety)
    calib_cache = {}
    for fid in missing:
        seq = fid[:2]
        if seq not in calib_cache:
            calib_cache[seq] = load_kitti_calib(os.path.join(paths["calib_dir"], f"{fid}.txt"))

    max_workers = max(1, int(hw_cfg.get("precache_num_workers", 8)))
    logger.info(
        f"Pre-processing {len(missing)} TJ4DRadSet radar condition maps ({target_w}x{target_h}, {splatting_mode}) "
        f"-> '{cache_dir}' (workers={max_workers})..."
    )

    def _process_one(fid: str):
        if multiframe_k > 0:
            pts, dt_norm = accumulate_multiframe_radar(fid, paths["velodyne_dir"], num_past_frames=multiframe_k)
        else:
            pts = load_radar_point_cloud(os.path.join(paths["velodyne_dir"], f"{fid}.bin"))
            dt_norm = None
        if splatting_mode == "legacy":
            cond_map = project_radar_to_2d(
                pts,
                calib=calib_cache[fid[:2]],
                target_res=target_res,
                proj_params=proj_params,
            )
            Image.fromarray(cond_map).save(os.path.join(cache_dir, f"{fid}.png"))
        else:
            cond_float = project_radar_to_multichannel(
                pts,
                calib=calib_cache[fid[:2]],
                target_res=target_res,
                proj_params=proj_params,
                dt_norm=dt_norm,
            )
            np.savez_compressed(
                os.path.join(cache_dir, f"{fid}.npz"),
                cond=cond_float.astype(np.float16),
                multiframe_k=np.int32(multiframe_k),
            )

    if max_workers == 1:
        for fid in tqdm(missing, desc="Pre-processing TJ4D 2D Radar Condition Maps"):
            _process_one(fid)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(
                tqdm(
                    executor.map(_process_one, missing),
                    total=len(missing),
                    desc="Pre-processing TJ4D 2D Radar Condition Maps",
                )
            )

    return cache_dir


def objective(trial, study, config, extra_config_override=None):
    ss = config.get("hpo", {}).get("search_space", {})

    learning_rate = trial.suggest_float(
        "learning_rate", float(ss["learning_rate"][0]), float(ss["learning_rate"][1]), log=True
    )
    micro_batch_size = trial.suggest_categorical("micro_batch_size", ss["micro_batch_size"])
    valid_batch_sizes = [b for b in ss["batch_size"] if b >= micro_batch_size]
    batch_size = trial.suggest_categorical("batch_size", valid_batch_sizes)
    weight_decay = trial.suggest_float(
        "weight_decay", float(ss["weight_decay"][0]), float(ss["weight_decay"][1]), log=True
    )
    warmup_steps = trial.suggest_int("warmup_steps", int(ss["warmup_steps"][0]), int(ss["warmup_steps"][1]), step=50)

    accumulation_steps = max(1, batch_size // micro_batch_size)
    config_override = {
        "training": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
        }
    }
    if "lr_scheduler" in ss:
        config_override["training"]["lr_scheduler"] = trial.suggest_categorical("lr_scheduler", ss["lr_scheduler"])
    if extra_config_override:
        deep_update(config_override, copy.deepcopy(extra_config_override))

    model_name = f"{config['model']['backbone']}_{config['model']['encoder']}"
    output_dir = config["model"].get("output_dir", "outputs")
    trial_dir = os.path.join(output_dir, model_name, f"trial_{trial.number}")

    try:
        score = train(config_path="config.yaml", config_override=config_override, trial=trial)

        if score == float("inf"):
            if os.path.exists(trial_dir):
                shutil.rmtree(trial_dir, ignore_errors=True)
            return float("inf")

        try:
            best_trial_num = study.best_trial.number
        except ValueError:
            best_trial_num = trial.number

        to_keep = {trial.number, best_trial_num}
        if len(to_keep) < 2 and trial.number > 0:
            to_keep.add(trial.number - 1)

        model_output_dir = os.path.join(output_dir, model_name)
        if os.path.exists(model_output_dir):
            for d in os.listdir(model_output_dir):
                if d.startswith("trial_"):
                    try:
                        t_num = int(d.split("_")[1])
                        if t_num not in to_keep:
                            shutil.rmtree(os.path.join(model_output_dir, d), ignore_errors=True)
                    except Exception:
                        continue
        return score

    except torch.cuda.OutOfMemoryError:
        logger.error(f"Trial {trial.number} failed due to OOM.")
        if os.path.exists(trial_dir):
            shutil.rmtree(trial_dir, ignore_errors=True)
        return float("inf")
    except optuna.exceptions.TrialPruned:
        if os.path.exists(trial_dir):
            shutil.rmtree(trial_dir, ignore_errors=True)
        raise
    except Exception as e:
        logger.error(f"Trial {trial.number} failed: {e}")
        logger.error(traceback.format_exc())
        if os.path.exists(trial_dir):
            shutil.rmtree(trial_dir, ignore_errors=True)
        return float("inf")
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser(
        description="TJ4DRadSet 4D Radar-to-Camera ControlNet HPO Runner (Default: RTX 4080 SUPER 16GB)"
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Enable local RTX 4050 (6GB VRAM) profile and run a 1-trial, 2-epoch Smoke Test only.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-trial CUDA smoke test (1~2 epochs) using the active hardware profile.",
    )
    parser.add_argument("--n-trials", type=int, default=None, help="Override HPO number of trials.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max training epochs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps.")
    parser.add_argument("--val-freq", type=int, default=None, help="Override validation frequency (steps).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Cap train dataset size (for smoke test).")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Cap val dataset size (for smoke test).")
    parser.add_argument("--skip-precache", action="store_true", help="Skip upfront 2D condition caching (project on-the-fly).")
    parser.add_argument("--skip-is", action="store_true", help="Skip final Inception Score calculation.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_cfg = config.get("data", {})
    hpo_cfg = config.get("hpo", {})
    local_profile = config.get("local_profile", {})
    data_dir = data_cfg.get("data_dir", "dataset")

    extra_config_override = {}
    is_smoke_mode = bool(args.local or args.smoke_test)

    if args.local:
        logger.info("=== LOCAL MODE (--local): RTX 4050 (6GB VRAM) Profile + Smoke Test ===")
        hw_override = copy.deepcopy(local_profile.get("hardware", {}))
        tr_override = copy.deepcopy(local_profile.get("training", {}))
        extra_config_override["hardware"] = hw_override
        extra_config_override["training"] = tr_override
        # Apply hardware override to local config copy as well (e.g. precache_num_workers)
        deep_update(config["hardware"], hw_override)
    else:
        logger.info("=== DEFAULT MODE: RTX 4080 SUPER (16GB VRAM) High-Throughput Profile ===")
        if args.smoke_test:
            logger.info("=== SMOKE TEST MODE ENABLED (1 Trial, 2 Epochs on 4080 SUPER profile) ===")
            extra_config_override["training"] = {
                "max_epochs": 2,
                "max_train_steps": 24,
                "val_loss_frequency": 12,
                "max_train_samples": 48,
                "max_val_samples": 16,
                "max_val_batches": 16,
                "learning_rate": 1e-4,
                "warmup_steps": 4,
                "num_inference_steps": 15,
                "eval_step_zero": True,
            }

    # Explicit CLI overrides take top precedence
    tr_cli = extra_config_override.setdefault("training", {})
    if args.epochs is not None:
        tr_cli["max_epochs"] = args.epochs
    if args.max_steps is not None:
        tr_cli["max_train_steps"] = args.max_steps
    if args.val_freq is not None:
        tr_cli["val_loss_frequency"] = args.val_freq
    if args.max_train_samples is not None:
        tr_cli["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        tr_cli["max_val_samples"] = args.max_val_samples

    # 1. Build leak-free sequence-level TJ4DRadSet splits (strictly excluding dataset/samples scenes)
    train_ids, val_ids, excluded_seqs = build_tj4d_splits(
        data_dir=data_dir,
        holdout_sequences=data_cfg.get("holdout_sequences"),
        splits_output_dir=data_cfg.get("splits_dir"),
        include_unlabeled_train_frames=bool(data_cfg.get("include_unlabeled_train_frames", False)),
    )
    logger.info(
        f"TJ4DRadSet splits ready: train={len(train_ids)}, val={len(val_ids)}, "
        f"holdout_sequences={excluded_seqs}"
    )

    if is_smoke_mode:
        n_trials = args.n_trials if args.n_trials is not None else 1
        study_name = "tj4d_smoke_test"
        storage_url = "sqlite:///hpo_smoke_test.db"
        run_precache = not args.skip_precache
        run_is = False
    else:
        n_trials = args.n_trials if args.n_trials is not None else int(hpo_cfg.get("n_trials", 10))
        study_name = hpo_cfg.get("study_name", "tj4d_ldm_controlnet_hpo")
        storage_url = hpo_cfg.get("storage_url", "sqlite:///hpo_experiment.db")
        run_precache = not args.skip_precache
        run_is = not args.skip_is

    if run_precache:
        if is_smoke_mode and tr_cli.get("max_train_samples"):
            max_tr = int(tr_cli["max_train_samples"])
            max_va = int(tr_cli.get("max_val_samples", 16))
            step_tr = max(len(train_ids) // max_tr, 1)
            step_va = max(len(val_ids) // max_va, 1)
            cache_ids = train_ids[::step_tr][:max_tr] + val_ids[::step_va][:max_va]
        else:
            cache_ids = train_ids + val_ids
        pre_process_conditions_2d(data_dir, config, frame_ids=cache_ids)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=int(hpo_cfg.get("n_startup_trials", 3)),
            n_warmup_steps=int(hpo_cfg.get("n_warmup_steps", 1000)),
            interval_steps=int(tr_cli.get("val_loss_frequency", config["training"].get("val_loss_frequency", 250))),
        ),
    )

    study.optimize(
        lambda t: objective(t, study, config, extra_config_override=extra_config_override),
        n_trials=n_trials,
    )

    logger.info(f"Optimization finished. Best trial Val Loss: {study.best_trial.value:.5f}")
    if run_is:
        logger.info("Calculating Final IS for Best Trial...")
        try:
            final_is = calculate_is_for_best_model(study.best_trial, args.config)
            logger.info(f"Final IS: {final_is:.4f}")
        except Exception as e:
            logger.error(f"Failed to calculate IS: {e}")


if __name__ == "__main__":
    main()
