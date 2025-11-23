"""Manager-based RL environment class for Unitree standing."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from unitree_stand_rl.config import UnitreeStandEnvCfg


class UnitreeStandEnv(ManagerBasedRLEnv):
    """Thin wrapper that exposes the observations from the configured managers."""

    cfg: UnitreeStandEnvCfg

    def __init__(self, cfg: UnitreeStandEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

    def step(self, action: torch.Tensor):
        return super().step(action)

    def get_observations(self) -> dict[str, torch.Tensor]:
        return self.observation_manager.compute()

