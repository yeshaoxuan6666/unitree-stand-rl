"""PPO training entry point for the Unitree standing task."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train a Unitree quadruped to stand using Isaac Lab + RSL-RL PPO.")
parser.add_argument("--num_envs", type=int, default=1024, help="Number of parallel simulation environments.")
parser.add_argument("--max_iterations", type=int, default=None, help="Number of PPO iterations (overrides cfg).")
parser.add_argument("--experiment_name", type=str, default="unitree_stand", help="Name used for logging/checkpoints.")
parser.add_argument("--seed", type=int, default=None, help="Global seed for the simulator and RL algorithm.")
parser.add_argument("--logdir", type=str, default="logs/rsl_rl/unitree_stand", help="Directory for runner logs.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from unitree_stand_rl.config import UnitreeStandEnvCfg  # noqa: E402
from unitree_stand_rl.env import UnitreeStandEnv  # noqa: E402
from unitree_stand_rl.rsl_rl_cfg import UnitreeStandPPORunnerCfg  # noqa: E402


def main():
    env_cfg = UnitreeStandEnvCfg()
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed

    env = UnitreeStandEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    runner_cfg = UnitreeStandPPORunnerCfg()
    if args_cli.max_iterations is not None:
        runner_cfg.max_iterations = args_cli.max_iterations
    if args_cli.experiment_name:
        runner_cfg.experiment_name = args_cli.experiment_name

    log_dir = Path(args_cli.logdir).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)

    runner = OnPolicyRunner(
        vec_env,
        runner_cfg.to_dict(),
        log_dir=str(log_dir),
        device=vec_env.device,
    )

    runner.learn(num_learning_iterations=runner_cfg.max_iterations, init_at_random_ep_len=True)

    vec_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

