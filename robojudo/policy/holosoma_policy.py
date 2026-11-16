"""RoboJuDo adapter for holosoma whole-body-tracking (WBT) ONNX policies, e.g. ppo_g1_29dof_dancing.onnx.

Holosoma WBT is BeyondMimic-style motion tracking, so this reuses BeyondMimicPolicy's playback machinery
(timestep, progress bar, [MOTION_RESET]/[MOTION_FADE_IN]/[MOTION_FADE_OUT], [MOTION_DONE], init pose = frame 0)
and only swaps in holosoma's I/O contract (see holosoma_inference WholeBodyTrackingPolicy):
  * obs terms are concatenated in ALPHABETICAL order (holosoma's ObservationManager sorts them):
      actions 29 | base_ang_vel 3 | dof_pos - default 29 | dof_vel 29 | motion_command 58 | motion_ref_ori_b 6
  * the reference body is torso_link; the ONNX emits its orientation per frame as `ref_quat_xyzw`
  * joint order, kp/kd, default pose and action scales all come from the ONNX metadata (JSON-encoded)
Needs an env that provides torso_quat (G1 envs with update_with_fk=True, torso_name="torso_link").
Like holosoma, the ONNX clamps time_step to its last frame, so with max_timestep=-1 the robot holds the final pose.
"""

import sys
import json
import logging

import numpy as np
import onnxruntime as ort
from pydantic import Field
from scipy.spatial.transform import Rotation as R

from robojudo.config import ASSETS_DIR
from robojudo.policy import Policy, policy_registry
from robojudo.policy.beyondmimic_policy import BeyondMimicPolicy
from robojudo.policy.policy_cfgs import BeyondMimicPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class HolosomaPolicyCfg(BeyondMimicPolicyCfg):
    """Usage: HolosomaPolicyCfg(policy_file="/path/to/model.onnx")"""

    policy_type: str = "HolosomaPolicy"
    # PolicyCfg reserves `policy_file` for a property, so the path field takes it as its constructor alias.
    onnx_file: str = Field(alias="policy_file")
    robot: str = ""
    obs_dof: DoFConfig | None = None  # filled from ONNX metadata
    action_dof: DoFConfig | None = None  # filled from ONNX metadata
    action_scales: list[float] = []  # derived from ONNX metadata
    without_state_estimator: bool = True  # holosoma WBT actor obs has no anchor pos / lin vel

    @property
    def policy_file(self) -> str:
        return self.onnx_file


@policy_registry.register
class HolosomaPolicy(BeyondMimicPolicy):
    def __init__(self, cfg_policy: HolosomaPolicyCfg, device: str = "cpu"):
        self.session = ort.InferenceSession(cfg_policy.policy_file, providers=["CPUExecutionProvider"])
        meta = {k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()}
        robot, names = meta["experiment_config"]["robot"], meta["dof_names"]
        default_pos = [robot["init_state"]["default_joint_angles"][n] for n in names]
        dof = DoFConfig(joint_names=names, default_pos=default_pos, stiffness=meta["kp"], damping=meta["kd"])
        # Skip BeyondMimicPolicy.__init__: its metadata keys/outputs differ from holosoma's.
        Policy.__init__(self, cfg_policy.model_copy(update={"obs_dof": dof, "action_dof": dof}), device)
        # Same rule as holosoma's JointControl: scale * effort_limit / kp when enabled, else a scalar.
        ctl, ratio = robot["control"], np.divide(robot["dof_effort_limit_list"], meta["kp"])
        self.action_scales = ctl["action_scale"] * (ratio if ctl["action_scales_by_effort_limit_over_p_gain"] else 1)
        self.max_timestep, self.use_motion_from_model = cfg_policy.max_timestep, True
        self.reset()

    def reset(self):
        super().reset()  # timestep, progress bar, and a dry-run inference that loads frame 0 into self.command
        self.last_action, self.yaw_fix = np.zeros(self.num_actions), None  # holosoma starts from zero actions

    def reset_alignment(self):
        self.yaw_fix = None

    def get_observation(self, env_data, ctrl_data):
        try: robot_ref = R.from_quat(env_data.torso_quat)
        except:
            logger.error("Environment did not provide torso_quat (torso rotation), which is required for this policy")
            sys.exit(10)
        motion_ref = R.from_quat(self.command["ref_quat_xyzw"])
        if self.yaw_fix is None:  # holosoma zeroes robot & motion yaw at start == turn the motion onto robot heading
            self.yaw_fix = R.from_euler("z", robot_ref.as_euler("ZYX")[0] - motion_ref.as_euler("ZYX")[0])
        motion_ref_ori_b = (robot_ref.inv() * self.yaw_fix * motion_ref).as_matrix()[:, :2].flatten()
        # actions | base_ang_vel | dof_pos | dof_vel | motion_command (joint_pos, joint_vel) | motion_ref_ori_b
        obs = [self.last_action, env_data.base_ang_vel, env_data.dof_pos - self.default_dof_pos, env_data.dof_vel]
        obs += [self.command["joint_pos"], self.command["joint_vel"], motion_ref_ori_b]
        return np.concatenate(obs), {"CALLBACK": ["[MOTION_DONE]"] if self.flag_motion_done else []}

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        names = ["actions", "joint_pos", "joint_vel", "ref_quat_xyzw"]
        feed = {"obs": obs[None].astype(np.float32), "time_step": np.array([[int(self.timestep)]], np.float32)}
        out = dict(zip(names, (o[0] for o in self.session.run(names, feed)), strict=True))
        self.last_action, self.command = out.pop("actions"), out  # command feeds the next observation
        return self.last_action * self.action_scales

    def debug_viz(self, *args):  # BeyondMimic's viz needs anchor-position extras holosoma doesn't produce
        pass

