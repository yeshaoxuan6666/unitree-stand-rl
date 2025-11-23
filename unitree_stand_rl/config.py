"""Environment configuration for the Unitree standing task."""

from __future__ import annotations

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as TermTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, math as math_utils

from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG

from unitree_stand_rl import rewards as stand_rewards

TARGET_BASE_HEIGHT = 0.34
MIN_BASE_HEIGHT = 0.22
MAX_TILT_RAD = 0.7


def base_height(env) -> torch.Tensor:
    """Current base height (z only)."""
    return env.scene["robot"].data.root_pos_w[:, 2].unsqueeze(-1)


def base_orientation(env) -> torch.Tensor:
    """Quaternion orientation (wxyz)."""
    return env.scene["robot"].data.root_quat_w


def foot_contact_flags(env, threshold: float = 5.0) -> torch.Tensor:
    """Binary contacts for each foot based on normal force magnitude."""
    sensor = env.scene.sensors["feet_contact_sensor"]
    forces = torch.linalg.norm(sensor.data.net_forces_w, dim=-1)
    return (forces > threshold).float()


def base_height_below(env, min_height: float = MIN_BASE_HEIGHT) -> torch.Tensor:
    """Termination trigger when the base drops too low."""
    base_z = env.scene["robot"].data.root_pos_w[:, 2]
    return base_z < min_height


def tilt_exceeded(env, max_tilt: float = MAX_TILT_RAD) -> torch.Tensor:
    """Termination trigger when |roll| or |pitch| exceeds the threshold."""
    quat = env.scene["robot"].data.root_quat_w
    roll, pitch, _ = math_utils.euler_xyz_from_quat(quat)
    return torch.logical_or(torch.abs(roll) > max_tilt, torch.abs(pitch) > max_tilt)


@configclass
class UnitreeStandSceneCfg(InteractiveSceneCfg):
    """Scene with a Unitree quadruped standing on a plane."""

    robot: ArticulationCfg = UNITREE_GO1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot.init_state.pos = (0.0, 0.0, 0.36)
    robot.spawn.activate_contact_sensors = True

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9)),
    )

    feet_contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_foot",
        history_length=2,
        track_air_time=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy inputs; the order is preserved during concatenation."""

        base_height = ObsTerm(func=base_height)
        base_orientation = ObsTerm(func=base_orientation)
        base_lin_vel = ObsTerm(func=mdp.root_lin_vel_w)
        base_ang_vel = ObsTerm(func=mdp.root_ang_vel_w)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        previous_action = ObsTerm(func=mdp.last_action)
        foot_contacts = ObsTerm(func=foot_contact_flags)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    """Action specifications."""

    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.35,
        use_default_offset=True,
    )


@configclass
class EventCfg:
    """Reset/randomization events."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.3, 0.6),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (-0.08, -0.03),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for stable standing."""

    upright = RewTerm(func=stand_rewards.upright_orientation_reward, weight=3.0, params={"max_tilt": 0.35})
    height = RewTerm(
        func=stand_rewards.height_tracking_reward,
        weight=2.0,
        params={"target_height": TARGET_BASE_HEIGHT, "tolerance": 0.035},
    )
    base_vel_penalty = RewTerm(
        func=stand_rewards.base_velocity_penalty,
        weight=-0.2,
        params={"lin_scale": 1.0, "ang_scale": 0.5},
    )
    action_mag_penalty = RewTerm(func=stand_rewards.action_magnitude_penalty, weight=-0.001)
    action_smoothness = RewTerm(func=stand_rewards.action_smoothness_penalty, weight=-0.003)
    torque_penalty = RewTerm(func=stand_rewards.torque_penalty, weight=-0.0002)
    contact_balance = RewTerm(
        func=stand_rewards.contact_balance_reward,
        weight=0.5,
        params={"min_normal_force": 5.0},
    )
    alive = RewTerm(func=stand_rewards.alive_bonus, weight=0.05)


@configclass
class TerminationsCfg:
    """Termination conditions."""

    time_out = TermTerm(func=mdp.time_out, time_out=True)
    base_height = TermTerm(func=base_height_below, params={"min_height": MIN_BASE_HEIGHT})
    tilt = TermTerm(func=tilt_exceeded, params={"max_tilt": MAX_TILT_RAD})


@configclass
class UnitreeStandEnvCfg(ManagerBasedRLEnvCfg):
    """Full RL environment configuration for Unitree standing."""

    scene: UnitreeStandSceneCfg = UnitreeStandSceneCfg(num_envs=1024, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    decimation = 4
    episode_length_s = 8.0

    def __post_init__(self):
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.viewer.eye = [2.5, 0.0, 1.5]
        self.viewer.lookat = [0.0, 0.0, 0.3]

        # align sensor update period with physics step
        if self.scene.feet_contact_sensor is not None:
            self.scene.feet_contact_sensor.update_period = self.sim.dt

