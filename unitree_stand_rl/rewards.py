"""Reward helpers for the Unitree standing task."""

from __future__ import annotations

import torch

from isaaclab.utils import math as math_utils


def upright_orientation_reward(env, max_tilt: float = 0.25) -> torch.Tensor:
    """Returns a smooth reward (0..1) that is highest when roll/pitch≈0."""
    quat = env.scene["robot"].data.root_quat_w
    roll, pitch, _ = math_utils.euler_xyz_from_quat(quat)
    tilt = torch.sqrt(roll**2 + pitch**2)
    normalized = tilt / max_tilt
    return torch.exp(-normalized * normalized)


def height_tracking_reward(env, target_height: float = 0.33, tolerance: float = 0.04) -> torch.Tensor:
    """Rewards base height staying near the desired standing height."""
    base_height = env.scene["robot"].data.root_pos_w[:, 2]
    normalized = (base_height - target_height) / tolerance
    return torch.exp(-normalized * normalized)


def base_velocity_penalty(env, lin_scale: float = 1.0, ang_scale: float = 0.5) -> torch.Tensor:
    """Returns the squared base velocity magnitude (to be used with a negative weight)."""
    lin_vel = env.scene["robot"].data.root_lin_vel_w
    ang_vel = env.scene["robot"].data.root_ang_vel_w
    lin_cost = lin_scale * torch.sum(lin_vel * lin_vel, dim=1)
    ang_cost = ang_scale * torch.sum(ang_vel * ang_vel, dim=1)
    return lin_cost + ang_cost


def action_magnitude_penalty(env) -> torch.Tensor:
    """Squared action magnitude."""
    return torch.sum(env.action_manager.action**2, dim=1)


def action_smoothness_penalty(env) -> torch.Tensor:
    """Penalty on action delta wrt previous step."""
    delta = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(delta * delta, dim=1)


def torque_penalty(env) -> torch.Tensor:
    """Squared joint torque usage."""
    torques = env.scene["robot"].data.applied_torque
    return torch.sum(torques * torques, dim=1)


def contact_balance_reward(env, min_normal_force: float = 5.0) -> torch.Tensor:
    """Rewards having multiple feet in gentle contact with the ground."""
    contact_sensor = env.scene.sensors["feet_contact_sensor"]
    forces = torch.linalg.norm(contact_sensor.data.net_forces_w, dim=-1)
    # contacts above threshold count as 1, average over all feet
    contact_flags = (forces > min_normal_force).float()
    return torch.mean(contact_flags, dim=1)


def alive_bonus(env) -> torch.Tensor:
    """Small constant bonus encouraging longer episodes."""
    return torch.ones(env.num_envs, device=env.device)

