# Unitree Standing Task

This directory contains a minimal Isaac Lab example for training a Unitree Go1/A1 (and similar quadrupeds) to stand stably.

## File Structure

- `config.py`: Full configuration of scene, observations, actions, rewards, and termination conditions.
- `env.py`: Environment class wrapping `ManagerBasedRLEnv`.
- `rewards.py`: Reward terms specific to the standing task.
- `rsl_rl_cfg.py`: Default hyperparameters for the RSL-RL PPO trainer.
- `train.py`: Entry script to build the environment, wrap VecEnv, and run PPO training.

## How to Run

```bash
cd C:\isaac-sim\isaac-sim-standalone-5.0.0-windows-x86_64
.\python.bat -m unitree_stand_rl.train --num_envs 1024 --experiment_name unitree_stand
```

Common arguments:

- `--num_envs`: Number of parallel environments (recommended 512–2048).
- `--max_iterations`: Total training iterations.
- `--logdir`: Directory for logs and checkpoints.
- `--seed`: Random seed for reproducibility.

Models are saved periodically according to `save_interval`, and TensorBoard logs are written to the specified `logdir`.

