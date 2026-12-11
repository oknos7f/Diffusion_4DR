"""
Clean, reproducible single-experiment training launcher for Phase 0 -> Phase 1 -> Phase 2 -> Full-Training.
Wraps `src.trainer.train` with isolated output directories (`outputs/runs/<exp_name>/`),
resolved config archiving, and wall-clock timing.
"""

import argparse
import copy
import json
import logging
import os
import time

import torch
import yaml

from hpo_runner import pre_process_conditions_2d
from src.trainer import deep_update, load_config, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Diffusion_4DR Reproducible Experiment Runner")
    parser.add_argument("--exp-name", type=str, required=True, help="Unique experiment name.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Base YAML config path.")
    parser.add_argument("--override-json", type=str, default="{}", help="JSON dict of config overrides.")
    parser.add_argument("--skip-precache", action="store_true", help="Skip upfront 2D condition cache.")
    return parser.parse_args()


def main():
    args = parse_args()
    base_cfg = load_config(args.config)
    overrides = json.loads(args.override_json) if args.override_json else {}

    exp_root = os.path.join("outputs", "runs", args.exp_name)
    os.makedirs(exp_root, exist_ok=True)
    overrides.setdefault("model", {})["output_dir"] = exp_root

    resolved = copy.deepcopy(base_cfg)
    deep_update(resolved, overrides)
    with open(os.path.join(exp_root, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)

    if not args.skip_precache:
        data_dir = resolved.get("data", {}).get("data_dir", "dataset")
        pre_process_conditions_2d(data_dir, resolved)

    t0 = time.time()
    best_val_loss = train(config_path=args.config, config_override=overrides, trial=None)
    elapsed_sec = time.time() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )

    model_name = f"{resolved['model']['backbone']}_{resolved['model']['encoder']}"
    summary = {
        "exp_name": args.exp_name,
        "best_val_loss": float(best_val_loss),
        "elapsed_sec": round(elapsed_sec, 1),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "checkpoint_best": os.path.join(exp_root, model_name, "checkpoint-best"),
        "checkpoint_final": os.path.join(exp_root, model_name, "checkpoint-final"),
    }
    with open(os.path.join(exp_root, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[Experiment Complete] {json.dumps(summary)}")


if __name__ == "__main__":
    main()
