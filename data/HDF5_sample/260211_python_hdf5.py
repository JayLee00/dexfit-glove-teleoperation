# Data Collection 

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

# Data Collector for KISTAR Reorientation Task {s,a,r, ...}
# Contributor: Chanyoung Ahn
# 2025-07-21

import argparse
from isaaclab.app import AppLauncher
import h5py

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Play a checkpoint of an RL agent from skrl."
)
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during training."
)
parser.add_argument(
    "--video_length",
    type=int,
    default=200,
    help="Length of the recorded video (in steps).",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Path to model checkpoint."
)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--rollouts", type=int, default=1, help="Number of rollouts.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=False,
    help="Run in real-time, if possible.",
)
parser.add_argument("--obj", type=int, default=None, help="object")

parser.add_argument(
    "--size",
    type=float,
    default=1.0,
    # default=1.2,
    help="object size configuration [0.6, 0.8, 1.0, 1.2]",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

import skrl
from packaging import version

# check for minimum supported skrl version
SKRL_VERSION = "1.4.2"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_mimic.data_collector import RobomimicDataCollector
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import (
    get_checkpoint_path,
    load_cfg_from_registry,
    parse_env_cfg,
)
from isaaclab.utils.assets import ISAACLAB_ASSETS_PRIME_DIR

from datetime import datetime

algorithm = args_cli.algorithm.lower()


def reorder_sim_joint(sim_joint_state, device=None, dtype=torch.float32):
    """
    sim_joint_state: Tensor/ndarray, shape [..., D] (D in {5,16})
      - 1D (D,)도 되고, 배치 포함 2D/ND도 됨. (마지막 축만 재정렬)
    return: same shape as input, columns reordered along last dim
    """
    x = torch.as_tensor(sim_joint_state, dtype=dtype, device=device)

    # 길이에 따른 재배열 인덱스(필요시 5차원 순서만 바꿔 넣으면 됨)
    perm_map = {
        16: torch.tensor(
            [3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14],
            dtype=torch.long,
            device=x.device,
        ),
        5: torch.tensor(
            [0, 1, 2, 3, 4], dtype=torch.long, device=x.device
        ),  # 아이덴티티
    }

    D = x.shape[-1]
    if D not in perm_map:
        raise ValueError(
            f"Unsupported sim_joint dimension: {D}. Only 5 or 16 are supported."
        )

    idx = perm_map[D]
    # 마지막 축 기준으로 column reordering (차원/배치 그대로 유지)
    y = torch.index_select(x, dim=-1, index=idx)
    return y


def main():
    """Play with skrl agent."""
    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    try:
        experiment_cfg = load_cfg_from_registry(
            args_cli.task, f"skrl_{algorithm}_cfg_entry_point"
        )
    except ValueError:
        experiment_cfg = load_cfg_from_registry(args_cli.task, "skrl_cfg_entry_point")

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join(
        "logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"]
    )
    log_root_path = os.path.abspath(log_root_path)
    # create isaac environment
    env = gym.make(
        args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None
    )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(
        env, ml_framework=args_cli.ml_framework
    )  # same as: `wrap_env(env, wrapper="auto")`

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"][
        "write_interval"
    ] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"][
        "checkpoint_interval"
    ] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    # set agent to evaluation mode
    runner.agent.set_running_mode("eval")

    # reset environment
    obs, _ = env.reset()
    timestep = 0

    #################### 데이터 수집 #################### 
    # PS 이 클래스 쓰는것 보다는 클래스에서 .add 같은거 보고 hdf5 만드는것만 참고하시면 될 것 같습니다. 
    log_dir = "./logs/collected_data"
    collector_interface = RobomimicDataCollector(
        env_name=args_cli.task,
        directory_path=log_dir,
        filename=f"collected_data_{datetime.now().strftime('%m%d_%H%M')}",
        num_demos=args_cli.rollouts,
        flush_freq=1,
    )
    collector_interface.reset()
    ####################################################

    num_envs = env.unwrapped.num_envs
    episode_lengths = torch.zeros(
        num_envs, dtype=torch.long, device=env.unwrapped.device
    )

    cur_demo = 0
    total_success = 0

    while (
        cur_demo < args_cli.rollouts
        and simulation_app.is_running()
        and collector_interface.is_collecting()
    ):
        start_time = time.time()
        with torch.inference_mode():
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            if hasattr(env, "possible_agents"):
                actions = {
                    a: outputs[-1][a].get("mean_actions", outputs[0][a])
                    for a in env.possible_agents
                }
            else:
                actions = outputs[-1].get("mean_actions", outputs[0])

            # env.step()의 모든 반환값(dones 포함)을 받음
            obs, rewards, terminated, truncated, info = env.step(actions)
            dones = terminated | truncated

            #################### 데이터 수집 #################### 
            _actions = env.unwrapped.hand.data.joint_pos_target.detach().cpu()
            sim_joint_state = env.unwrapped.hand.data.joint_pos.detach().cpu()

            collector_interface.add("actions", _actions)
            collector_interface.add("sim_joint", sim_joint_state)
            sim_joint_real = reorder_sim_joint(sim_joint_state)
            collector_interface.add("sim_joint_real", sim_joint_real)

            cur_targets_cpu = env.unwrapped.cur_targets.detach().cpu()
            collector_interface.add("cur_action_target", cur_targets_cpu)

            # Objects
            obj_position = env.unwrapped.object_pos.detach().cpu()
            obj_orientation = env.unwrapped.object_rot.detach().cpu()

            collector_interface.add("obj_position", obj_position)
            collector_interface.add("obj_orientation", obj_orientation)

            # figertips
            fingertip_pos = env.unwrapped.fingertip_pos.reshape(-1, 12).detach().cpu()
            fingertip_rot = env.unwrapped.fingertip_rot.reshape(-1, 16).detach().cpu()
            collector_interface.add("fingertip_pos", fingertip_pos)
            collector_interface.add("fingertip_rot", fingertip_rot)

            # ft_data
            ft_data = env.unwrapped.ft_diff_norm.reshape(-1, 12).detach().cpu()
            collector_interface.add("kinesthetic", ft_data)

            # Cutaneous
            contact_data = env.unwrapped.contact_data.detach().cpu()
            collector_interface.add("contact", contact_data)

            # 로봇 관절 순서 재배열
            cur_action_target_robot = torch.tensor(
                [
                    cur_targets_cpu[0][i]
                    for i in [3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14]
                ]
            ).reshape(1, -1)
            collector_interface.add("cur_real_target", cur_action_target_robot)
            collector_interface.add("dones", dones.detach().cpu())
            ####################################################

            episode_lengths += 1

            if torch.any(dones):
                reset_env_ids = dones.nonzero(as_tuple=False)[:, 0]

                finished_lengths = episode_lengths[reset_env_ids]
                ids_to_save = reset_env_ids[finished_lengths >= 40]
                ids_to_discard = reset_env_ids[finished_lengths < 40]
                
                # ids_to_save = reset_env_ids[finished_lengths >= 400]
                # ids_to_discard = reset_env_ids[finished_lengths < 400]

                # 3) 저장된 데모의 성공률 집계
                if len(ids_to_save) > 0:
                    print(f"SAVED {len(ids_to_save)} demos (length >= 400).")
                    collector_interface.flush(ids_to_save)

                if len(ids_to_discard) > 0:
                    for env_index in ids_to_discard:
                        collector_interface._dataset[f"env_{env_index.item()}"] = dict()

                # 마지막에 길이 리셋
                if len(reset_env_ids) > 0:
                    episode_lengths[reset_env_ids] = 0

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
