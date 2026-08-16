"""Collect unsuccessful OpenVLA rollouts as LIBERO HDF5 episodes.

The paper's ``*_retry`` training mixtures do not contain successful retries.
They mix successful LIBERO demonstrations with terminal windows from failed
policy rollouts. This script creates the raw failed rollout HDF5 files; convert
them with ``scripts/data/libero_hdf5_to_rlds.py`` afterwards.

Example (200 LIBERO-10 rollouts, 20 initial states per task):
    python experiments/robot/libero/generate_libero_failure_dataset.py \
        --pretrained_checkpoint openvla/openvla-7b \
        --adapter_path /path/to/openvla-libero-10-adapter \
        --dataset_statistics_path /path/to/dataset_statistics.json \
        --task_suite_name libero_10 \
        --num_trials_per_task 20 \
        --libero_target_dir /path/to/libero_10_failure_200try
"""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import draccus
import h5py
import numpy as np
import robosuite.utils.transform_utils as T
import torch
import tqdm
import wandb
from libero.libero import benchmark
from peft import PeftModel
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, os.fspath(REPO_ROOT))

import experiments.robot.openvla_utils as openvla_utils
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_fine_action_withscore, get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_image_resize_size,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import TcotSearchForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

os.environ["TOKENIZERS_PARALLELISM"] = "false"

MAX_STEPS = {
    "libero_spatial": 180,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 400,
    "libero_90": 400,
}


@dataclass
class GenerateConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = "openvla/openvla-7b"
    adapter_path: Optional[Path] = None
    dataset_statistics_path: Optional[Path] = None
    processor_path: Optional[Union[str, Path]] = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    attn_implementation: str = "flash_attention_2"
    device: str = "cuda:0"
    center_crop: bool = True

    task_suite_name: str = "libero_10"
    num_steps_wait: int = 10
    num_trials_per_task: int = 20
    max_steps: Optional[int] = None

    libero_target_dir: Path = Path("datasets/libero_failure_cases")
    overwrite: bool = False
    save_videos: bool = False
    local_log_dir: Path = Path("experiments/logs")
    run_id_note: Optional[str] = "generate_failure_rollouts"

    use_wandb: bool = False
    wandb_project: str = "openvla-libero"
    wandb_entity: Optional[str] = None
    seed: int = 7


def _prepare_output_dir(path: Path, overwrite: bool) -> Path:
    path = path.expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    existing = list(path.glob("*.hdf5"))
    if existing and not overwrite:
        raise FileExistsError(
            f"{path} already contains {len(existing)} HDF5 files. "
            "Use --overwrite True only when replacing that exact dataset."
        )
    return path


def _load_model(cfg: GenerateConfig, device: torch.device):
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, TcotSearchForActionPrediction)

    model = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        attn_implementation=cfg.attn_implementation,
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if cfg.adapter_path is not None:
        model = PeftModel.from_pretrained(model, cfg.adapter_path)
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        model = model.to(device)

    statistics_path = cfg.dataset_statistics_path
    if statistics_path is None and Path(str(cfg.pretrained_checkpoint)).is_dir():
        statistics_path = Path(cfg.pretrained_checkpoint) / "dataset_statistics.json"
    if statistics_path is None or not statistics_path.is_file():
        raise FileNotFoundError(
            "Action normalization statistics are required. Pass "
            "--dataset_statistics_path /path/to/dataset_statistics.json."
        )
    with statistics_path.open() as stream:
        model.norm_stats = json.load(stream)
    return model


def _save_failure(group: h5py.Group, episode_id: int, buffers: dict) -> None:
    if not buffers["actions"]:
        return
    episode = group.create_group(f"demo_{episode_id}")
    observations = episode.create_group("obs")
    observations.create_dataset("gripper_states", data=np.stack(buffers["gripper_states"]))
    observations.create_dataset("joint_states", data=np.stack(buffers["joint_states"]))
    observations.create_dataset("ee_states", data=np.stack(buffers["ee_states"]))
    observations.create_dataset("ee_pos", data=np.stack(buffers["ee_states"])[:, :3])
    observations.create_dataset("ee_ori", data=np.stack(buffers["ee_states"])[:, 3:])
    observations.create_dataset("agentview_rgb", data=np.stack(buffers["agentview_images"]))
    observations.create_dataset("eye_in_hand_rgb", data=np.stack(buffers["wrist_images"]))
    episode.create_dataset("actions", data=np.stack(buffers["actions"]))
    episode.create_dataset("states", data=np.stack(buffers["states"]))
    episode.create_dataset("robot_states", data=np.stack(buffers["robot_states"]))
    episode.create_dataset("rewards", data=np.zeros(len(buffers["actions"]), dtype=np.uint8))
    episode.create_dataset("dones", data=np.zeros(len(buffers["actions"]), dtype=np.uint8))


def _new_buffers() -> dict:
    return {
        "states": [],
        "actions": [],
        "ee_states": [],
        "gripper_states": [],
        "joint_states": [],
        "robot_states": [],
        "agentview_images": [],
        "wrist_images": [],
    }


def _record_step(buffers: dict, env, obs: dict, action: np.ndarray) -> None:
    buffers["states"].append(env.sim.get_state().flatten())
    buffers["robot_states"].append(
        np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
    )
    buffers["actions"].append(np.asarray(action))
    buffers["gripper_states"].append(obs["robot0_gripper_qpos"])
    buffers["joint_states"].append(obs["robot0_joint_pos"])
    buffers["ee_states"].append(
        np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"])))
    )
    buffers["agentview_images"].append(obs["agentview_image"])
    buffers["wrist_images"].append(obs["robot0_eye_in_hand_image"])


@draccus.wrap()
def generate_failure_dataset(cfg: GenerateConfig) -> None:
    if cfg.model_family != "openvla":
        raise ValueError("Failure collection currently supports model_family=openvla only.")
    if cfg.task_suite_name not in MAX_STEPS:
        raise ValueError(f"Unsupported suite: {cfg.task_suite_name}")
    if cfg.load_in_8bit and cfg.load_in_4bit:
        raise ValueError("Choose at most one quantization mode.")

    output_dir = _prepare_output_dir(cfg.libero_target_dir, cfg.overwrite)
    cfg.local_log_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    openvla_utils.DEVICE = device
    set_seed_everywhere(cfg.seed)

    cfg.unnorm_key = cfg.task_suite_name
    model = _load_model(cfg, device)
    if cfg.unnorm_key not in model.norm_stats:
        fallback = f"{cfg.unnorm_key}_no_noops"
        if fallback in model.norm_stats:
            cfg.unnorm_key = fallback
        else:
            raise KeyError(f"No action statistics for {cfg.task_suite_name}: {model.norm_stats.keys()}")
    processor = get_processor(cfg)

    run_id = f"GENERATE-FAILURE-{cfg.task_suite_name}-{DATE_TIME}"
    if cfg.run_id_note:
        run_id += f"--{cfg.run_id_note}"
    log_path = cfg.local_log_dir / f"{run_id}.txt"
    metadata_path = output_dir / "metadata.json"

    if cfg.use_wandb:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=run_id)

    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    max_steps = cfg.max_steps or MAX_STEPS[cfg.task_suite_name]
    resize_size = get_image_resize_size(cfg)
    metadata = {
        "task_suite_name": cfg.task_suite_name,
        "seed": cfg.seed,
        "num_trials_per_task": cfg.num_trials_per_task,
        "max_steps": max_steps,
        "num_steps_wait": cfg.num_steps_wait,
        "episodes": {},
    }
    total_episodes = total_successes = total_failures = 0

    with log_path.open("w") as log_file:
        for task_id in tqdm.tqdm(range(suite.n_tasks), desc="tasks"):
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            if cfg.num_trials_per_task > len(initial_states):
                raise ValueError(
                    f"Requested {cfg.num_trials_per_task} trials, but task {task_id} has only "
                    f"{len(initial_states)} initial states."
                )
            env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
            hdf5_path = output_dir / f"{task.name}_demo.hdf5"
            task_failures = 0

            with h5py.File(hdf5_path, "w") as target:
                group = target.create_group("data")
                for episode_id in tqdm.tqdm(range(cfg.num_trials_per_task), desc=task.name, leave=False):
                    env.reset()
                    obs = env.set_init_state(initial_states[episode_id])
                    buffers = _new_buffers()
                    replay_images = []
                    done = False

                    for step in range(max_steps + cfg.num_steps_wait):
                        if step < cfg.num_steps_wait:
                            obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
                            continue

                        image = get_libero_image(obs, resize_size)
                        observation = {
                            "full_image": image,
                            "state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                        }
                        action, _ = get_fine_action_withscore(
                            cfg,
                            model,
                            observation,
                            task_description,
                            processor=processor,
                            center_crop=cfg.center_crop,
                        )
                        action = normalize_gripper_action(action, binarize=True)
                        action = invert_gripper_action(action)
                        _record_step(buffers, env, obs, action)
                        if cfg.save_videos:
                            replay_images.append(image)

                        obs, _, done, _ = env.step(action.tolist())
                        if done:
                            break

                    total_episodes += 1
                    total_successes += int(done)
                    total_failures += int(not done)
                    episode_key = f"{task.name}/demo_{episode_id}"
                    metadata["episodes"][episode_key] = {
                        "success": bool(done),
                        "initial_state": initial_states[episode_id].tolist(),
                        "recorded_steps": len(buffers["actions"]),
                    }
                    if not done:
                        _save_failure(group, episode_id, buffers)
                        task_failures += 1

                    if cfg.save_videos:
                        save_rollout_video(
                            replay_images,
                            total_episodes,
                            success=done,
                            task_description=task_description,
                            log_file=log_file,
                            note=cfg.run_id_note,
                        )
                    log_file.write(
                        f"{episode_key}: success={done}, recorded_steps={len(buffers['actions'])}\n"
                    )
                    log_file.flush()
                    metadata_path.write_text(json.dumps(metadata, indent=2))

            if not task_failures:
                log_file.write(f"Warning: no failed episodes for {task.name}\n")

        summary = {
            "total_episodes": total_episodes,
            "total_successes": total_successes,
            "total_failures": total_failures,
        }
        metadata["summary"] = summary
        metadata_path.write_text(json.dumps(metadata, indent=2))
        log_file.write(json.dumps(summary) + "\n")

    if cfg.use_wandb:
        wandb.log(summary)
        wandb.save(os.fspath(log_path))
    print(f"Saved {total_failures} failed rollouts from {total_episodes} trials to {output_dir}")


if __name__ == "__main__":
    generate_failure_dataset()
