"""Replay official LIBERO demonstrations into the 256x256 TCoT HDF5 schema.

The replay removes no-op actions and drops demonstrations that do not succeed
under the installed LIBERO/robosuite version. Episode IDs are preserved so the
result remains aligned with the released trajectory annotations.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import robosuite.utils.transform_utils as T
import tqdm
from libero.libero import benchmark

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, os.fspath(REPO_ROOT))

from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env

IMAGE_RESOLUTION = 256


def is_noop(action: np.ndarray, previous_action: np.ndarray | None = None, threshold: float = 1e-4) -> bool:
    arm_is_static = np.linalg.norm(action[:-1]) < threshold
    return arm_is_static if previous_action is None else arm_is_static and action[-1] == previous_action[-1]


def demo_ids(group: h5py.Group) -> list[int]:
    return sorted(int(key.removeprefix("demo_")) for key in group if key.startswith("demo_"))


def save_demo(target: h5py.Group, demo_id: int, data: dict) -> None:
    episode = target.create_group(f"demo_{demo_id}")
    observations = episode.create_group("obs")
    observations.create_dataset("gripper_states", data=np.stack(data["gripper_states"]))
    observations.create_dataset("joint_states", data=np.stack(data["joint_states"]))
    observations.create_dataset("ee_states", data=np.stack(data["ee_states"]))
    observations.create_dataset("ee_pos", data=np.stack(data["ee_states"])[:, :3])
    observations.create_dataset("ee_ori", data=np.stack(data["ee_states"])[:, 3:])
    observations.create_dataset("agentview_rgb", data=np.stack(data["agentview_images"]))
    observations.create_dataset("eye_in_hand_rgb", data=np.stack(data["wrist_images"]))
    episode.create_dataset("actions", data=np.stack(data["actions"]))
    episode.create_dataset("states", data=np.stack(data["states"]))
    episode.create_dataset("robot_states", data=np.stack(data["robot_states"]))
    rewards = np.zeros(len(data["actions"]), dtype=np.uint8)
    dones = np.zeros(len(data["actions"]), dtype=np.uint8)
    rewards[-1] = dones[-1] = 1
    episode.create_dataset("rewards", data=rewards)
    episode.create_dataset("dones", data=dones)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--libero_task_suite",
        required=True,
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"),
    )
    parser.add_argument("--libero_raw_data_dir", required=True, type=Path)
    parser.add_argument("--libero_target_dir", required=True, type=Path)
    parser.add_argument("--metadata_path", type=Path)
    parser.add_argument("--settle_steps", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = args.libero_raw_data_dir.expanduser().resolve()
    target_dir = args.libero_target_dir.expanduser().resolve()
    metadata_path = args.metadata_path or target_dir / "metadata.json"
    if not raw_dir.is_dir():
        raise NotADirectoryError(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if list(target_dir.glob("*.hdf5")):
        raise FileExistsError(f"Refusing to overwrite existing HDF5 files under {target_dir}")

    suite = benchmark.get_benchmark_dict()[args.libero_task_suite]()
    metadata = {"task_suite_name": args.libero_task_suite, "episodes": {}}
    replayed = successful = noops = 0

    for task_id in tqdm.tqdm(range(suite.n_tasks), desc="tasks"):
        task = suite.get_task(task_id)
        env, task_description = get_libero_env(task, "openvla", resolution=IMAGE_RESOLUTION)
        source_path = raw_dir / f"{task.name}_demo.hdf5"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        target_path = target_dir / source_path.name

        with h5py.File(source_path, "r") as source, h5py.File(target_path, "w") as output:
            output_group = output.create_group("data")
            for demo_id in tqdm.tqdm(demo_ids(source["data"]), desc=task.name, leave=False):
                original = source["data"][f"demo_{demo_id}"]
                original_actions = original["actions"][()]
                original_states = original["states"][()]

                env.reset()
                obs = env.set_init_state(original_states[0])
                for _ in range(args.settle_steps):
                    obs, _, done, _ = env.step(get_libero_dummy_action("openvla"))

                data = {key: [] for key in (
                    "states", "actions", "ee_states", "gripper_states", "joint_states",
                    "robot_states", "agentview_images", "wrist_images"
                )}
                done = False
                for action in original_actions:
                    previous = data["actions"][-1] if data["actions"] else None
                    if is_noop(action, previous):
                        noops += 1
                        continue
                    data["states"].append(original_states[0] if not data["states"] else env.sim.get_state().flatten())
                    data["robot_states"].append(
                        np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
                    )
                    data["actions"].append(action)
                    data["gripper_states"].append(obs["robot0_gripper_qpos"])
                    data["joint_states"].append(obs["robot0_joint_pos"])
                    data["ee_states"].append(
                        np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"])))
                    )
                    data["agentview_images"].append(obs["agentview_image"])
                    data["wrist_images"].append(obs["robot0_eye_in_hand_image"])
                    obs, _, done, _ = env.step(action.tolist())

                replayed += 1
                successful += int(done)
                key = f"{source_path.name}/demo_{demo_id}"
                metadata["episodes"][key] = {
                    "task": task_description,
                    "success": bool(done),
                    "source_steps": len(original_actions),
                    "retained_steps": len(data["actions"]),
                }
                if done and data["actions"]:
                    save_demo(output_group, demo_id, data)
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                metadata_path.write_text(json.dumps(metadata, indent=2))

    metadata["summary"] = {
        "replayed": replayed,
        "successful": successful,
        "filtered_noop_actions": noops,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata["summary"], indent=2))


if __name__ == "__main__":
    main()
