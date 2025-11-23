# Unitree 站立任务

该目录包含一个在 Isaac Lab 中训练 Unitree Go1/A1 等四足机器人稳定站立的最小示例。

## 文件结构

- `config.py`：场景、观测、动作、奖励与终止条件的完整配置。
- `env.py`：封装 `ManagerBasedRLEnv` 的环境类。
- `rewards.py`：站立任务专用的奖励项实现。
- `rsl_rl_cfg.py`：RSL-RL PPO 训练器的默认超参数。
- `train.py`：入口脚本，创建环境、封装 VecEnv，并运行 PPO 训练。

## 运行方式

```bash
cd C:\isaac-sim\isaac-sim-standalone-5.0.0-windows-x86_64
.\python.bat -m unitree_stand_rl.train --num_envs 1024 --experiment_name unitree_stand
```

常用参数：

- `--num_envs`：并行环境数量（建议 512~2048）。
- `--max_iterations`：训练迭代次数。
- `--logdir`：日志与 checkpoint 输出目录。
- `--seed`：复现实验的随机种子。

训练过程中会按照 `save_interval` 周期自动保存模型，TensorBoard 日志位于指定的 `logdir`。

