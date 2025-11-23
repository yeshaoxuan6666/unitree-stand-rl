"""Unitree 站立强化学习任务包。"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ("UnitreeStandEnvCfg", "UnitreeStandEnv")


def __getattr__(name: str) -> Any:
    """Lazy import heavy Isaac Lab dependencies to avoid requiring Kit before AppLauncher."""
    if name == "UnitreeStandEnvCfg":
        return import_module(".config", __name__).UnitreeStandEnvCfg
    if name == "UnitreeStandEnv":
        return import_module(".env", __name__).UnitreeStandEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

