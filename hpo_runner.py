import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import optuna
import yaml
import numpy as np
import torch
import shutil
import logging
import traceback
import gc
from PIL import Image
from src.trainer import train

# Setup logging for HPO
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def pre_process_conditions_2d(data_dir, config):
    polar_dir = os.path.join(data_dir, "conditions")
    if not os.path.exists(polar_dir):
        return
    cond_2d_dir = os.path.join(data_dir, "conditions_2d")
    os.makedirs(cond_2d_dir, exist_ok=True)

    data_cfg = config.get("data", {})
    target_res = data_cfg.get("rgb_target_resolution", 512)
    num_points = data_cfg.get("rpc_num_points", 4096)
    calib_params = {
        "rgb_raw_width": data_cfg.get("rgb_raw_width", 2560),
        "rgb_raw_height": data_cfg.get("rgb_raw_height", 720),
    }

    rpc_files = [f for f in os.listdir(polar_dir) if f.endswith(".npy")]
    from src.dataset import project_radar_to_2d
    from tqdm import tqdm
    for f in tqdm(rpc_files, desc="Pre-processing 2D Radar Condition Maps"):
        base_name = os.path.splitext(f)[0]
        target_path = os.path.join(cond_2d_dir, f"{base_name}.png")
        if os.path.exists(target_path):
            continue
        rpc_4d = np.load(os.path.join(polar_dir, f))
        cond_map = project_radar_to_2d(
            rpc_4d,
            target_res=target_res,
            num_points=num_points,
            calib_params=calib_params,
        )
        Image.fromarray(cond_map).save(target_path)


def setup_static_splits(data_dir, output_dir, config=None):
    data_cfg = (config or {}).get("data", {})
    train_path = data_cfg.get("train_idx_path", os.path.join(output_dir, "train_idx.npy"))
    val_path = data_cfg.get("val_idx_path", os.path.join(output_dir, "val_idx.npy"))

    if os.path.exists(train_path) and os.path.exists(val_path):
        return train_path, val_path

    rgb_files = sorted([f for f in os.listdir(os.path.join(data_dir, "images")) if f.endswith(".png")])
    rpc_files = sorted([f for f in os.listdir(os.path.join(data_dir, "conditions")) if f.endswith(".npy")])
    rgb_names = {os.path.splitext(f)[0] for f in rgb_files}
    rpc_names = {os.path.splitext(f)[0] for f in rpc_files}
    common_names = sorted(list(rgb_names.intersection(rpc_names)))
    indices = np.arange(len(common_names))
    np.random.seed(42)
    np.random.shuffle(indices)
    split_idx = int(len(common_names) * 8 / 9)
    os.makedirs(os.path.dirname(train_path) or output_dir, exist_ok=True)
    if not os.path.exists(train_path):
        np.save(train_path, indices[:split_idx])
    if not os.path.exists(val_path):
        np.save(val_path, indices[split_idx:])
    return train_path, val_path


def objective(trial, study, config):
    ss = config.get("hpo", {}).get("search_space", {})

    # Sample Hyperparameters from Search Space in Config
    learning_rate = trial.suggest_float("learning_rate", ss["learning_rate"][0], ss["learning_rate"][1], log=True)
    micro_batch_size = trial.suggest_categorical("micro_batch_size", ss["micro_batch_size"])
    valid_batch_sizes = [b for b in ss["batch_size"] if b >= micro_batch_size]
    batch_size = trial.suggest_categorical("batch_size", valid_batch_sizes)
    weight_decay = trial.suggest_float("weight_decay", ss["weight_decay"][0], ss["weight_decay"][1], log=True)
    warmup_steps = trial.suggest_int("warmup_steps", ss["warmup_steps"][0], ss["warmup_steps"][1], step=50)

    accumulation_steps = batch_size // micro_batch_size
    config_override = {
        "training": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
        },
    }
    if "lr_scheduler" in ss:
        config_override["training"]["lr_scheduler"] = trial.suggest_categorical("lr_scheduler", ss["lr_scheduler"])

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
        torch.cuda.empty_cache()


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    hpo_cfg = config.get("hpo", {})
    pre_process_conditions_2d("dataset", config)
    train_path, val_path = setup_static_splits("dataset", "dataset/splits", config)

    study = optuna.create_study(
        study_name=hpo_cfg.get("study_name", "ldm_controlnet_hpo"),
        storage=hpo_cfg.get("storage_url", "sqlite:///hpo_experiment.db"),
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=hpo_cfg.get("n_startup_trials", 3),
            n_warmup_steps=hpo_cfg.get("n_warmup_steps", 1000),
            interval_steps=config["training"].get("val_loss_frequency", 250)
        )
    )

    study.optimize(lambda t: objective(t, study, config), n_trials=hpo_cfg.get("n_trials", 15))

    logger.info(f"Optimization finished. Best trial Val Loss: {study.best_trial.value}")
    logger.info("Calculating Final IS for Best Trial...")
    from src.trainer import calculate_is_for_best_model
    try:
        final_is = calculate_is_for_best_model(study.best_trial, "config.yaml")
        logger.info(f"Final IS: {final_is}")
    except Exception as e:
        logger.error(f"Failed to calculate IS: {e}")


if __name__ == "__main__":
    main()
