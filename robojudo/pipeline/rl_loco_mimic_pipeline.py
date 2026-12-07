import logging
from collections.abc import Callable
from enum import Enum, auto

import numpy as np

import robojudo.environment
from robojudo.controller import CtrlManager
from robojudo.environment import Environment
from robojudo.pipeline import Pipeline, pipeline_registry
from robojudo.pipeline.pipeline_cfgs import RlLocoMimicPipelineCfg
from robojudo.pipeline.rl_multi_policy_pipeline import PolicyManager, RlMultiPolicyPipeline
from robojudo.pipeline.rl_pipeline import PolicyWrapper
from robojudo.policy import PolicyCfg
from robojudo.tools.transition_logger import TransitionLogger
from robojudo.utils.interp import ease
from robojudo.utils.progress import ProgressBar

logger = logging.getLogger(__name__)


class PolicyInterpManager(PolicyManager):
    class InterpState(Enum):
        IDLE = auto()
        START = auto()
        IN_PROGRESS = auto()
        END = auto()

    DURATIONS_LOCO_MIMIC = [0, 75, 25]  # [start, in-progress, end] in steps
    DURATIONS_MIMIC_LOCO = [25, 75, 0]  # [start, in-progress, end] in steps

    def __init__(
        self,
        cfg_policy_loco: PolicyCfg,
        cfg_policies: list[PolicyCfg],
        env: Environment,
        loco_dof_pos: np.ndarray | None = None,
        device: str = "cpu",
        cfg: RlLocoMimicPipelineCfg | None = None,
        freq: float = 50.0,
    ):
        cfg_policies_all = [cfg_policy_loco] + cfg_policies
        super().__init__(cfg_policies_all, env, device)

        # T-pose round-trip transition config (optional; None keeps legacy behavior)
        self.freq = freq
        self.roundtrip_enabled = bool(cfg.enable_tpose_roundtrip) if cfg is not None else False
        if self.roundtrip_enabled:
            assert cfg.t_pose is not None, "t_pose must be set when enable_tpose_roundtrip is True"
            assert len(cfg.t_pose) == env.dof_cfg.num_dofs, (
                f"t_pose has {len(cfg.t_pose)} entries, expected {env.dof_cfg.num_dofs}"
            )
            self.t_pose = np.asarray(cfg.t_pose, dtype=np.float32)
        else:
            self.t_pose = None
        self.easing = cfg.easing if cfg is not None else "quintic"
        self.to_tpose_steps = max(1, round((cfg.to_tpose_s if cfg is not None else 1.0) * self.freq))
        self.hold_steps = max(1, round((cfg.hold_s if cfg is not None else 2.0) * self.freq))
        self.from_tpose_steps = max(1, round((cfg.from_tpose_s if cfg is not None else 1.0) * self.freq))

        # Control-command crossfade, shared by round-trip and legacy switches.
        self.crossfade_steps = max(1, round((cfg.crossfade_s if cfg is not None else 0.5) * self.freq))
        self._last_pd_target: np.ndarray | None = None
        self._crossfade_from: np.ndarray | None = None
        self._crossfade_step = 0

        # Round-trip state machine: idle -> to_tpose -> hold -> from_tpose -> crossfade -> idle
        self.phase = "idle"
        self._phase_step = 0
        self._phase_from: np.ndarray | None = None
        self._phase_target: np.ndarray | None = None
        self._rt_target_policy_id: int | None = None

        self.policy_loco_id = 0
        self.policy_mimic_num = len(cfg_policies)
        assert self.policy_mimic_num > 0, "At least one mimic policy is required for switching."
        self.policy_mimic_ids = list(range(1, self.policy_mimic_num + 1))
        self.policy_mimic_idx = 0

        # Interpolation variables
        self.interp_state = self.InterpState.IDLE
        self.interp_timestep = 0
        self.interp_durations = [20, 40, 20]  # [start, in-progress, end] in steps
        self.interp_pbar = None
        self.interp_callback_start = None
        self.interp_callback_end = None
        self.interp_alpha: float | None = None
        """Interpolation weight in effect (0 -> start pose, 1 -> target pose); None when not interpolating."""

        self.loco_dof_pos = loco_dof_pos if loco_dof_pos is not None else self.env.default_pos.copy()
        self.override_dof_pos = self.loco_dof_pos.copy()

    def set_policy(self, policy_id: int):
        previous_policy_id = self.current_policy_id
        super().set_policy(policy_id)
        if policy_id != previous_policy_id:
            self._start_crossfade()

    def _start_crossfade(self):
        self._crossfade_from = self._last_pd_target
        self._crossfade_step = 0

    def blend_pd_target(self, pd_target: np.ndarray) -> np.ndarray:
        if self._crossfade_from is None or self._crossfade_step >= self.crossfade_steps:
            return pd_target
        if self._crossfade_step == 0:
            return self._crossfade_from.copy()
        beta = ease(self._crossfade_step / self.crossfade_steps, "quintic")
        return (1.0 - beta) * self._crossfade_from + beta * pd_target

    def record_pd_target(self, pd_target: np.ndarray):
        """Save the dispatched target and advance the fade by one control tick."""
        self._last_pd_target = pd_target.copy()
        if self._crossfade_from is not None:
            if self._crossfade_step >= self.crossfade_steps:
                self._crossfade_from = None
            else:
                self._crossfade_step += 1

    def _interpolate_init(
        self,
        get_target_pos: Callable[[], np.ndarray],
        durations: list[int],
        callback_start=None,
        callback_end=None,
    ):
        self.interp_get_target_pos = get_target_pos
        self.interp_durations = durations
        self.interp_callback_start = callback_start
        self.interp_callback_end = callback_end
        self.interp_pbar = ProgressBar("Interpolation", durations[1])

        self.interp_state = self.InterpState.START
        self.interp_alpha = 0.0
        # Starting Tasks
        self.timer.add(self._interpolate_start, delay_steps=durations[0])
        # Ending Tasks
        self.timer.add(self._interpolate_end, delay_steps=sum(durations) + 1)

    def _interpolate_start(self):
        if self.interp_state != self.InterpState.START:
            return
        if self.interp_callback_start is not None:
            self.interp_callback_start()
            self.interp_callback_start = None

        start_pos = self._last_pd_target if self._last_pd_target is not None else self.env.dof_pos
        self.interp_start_pos = start_pos.copy()
        self.interp_target_pos = self.interp_get_target_pos()
        self.interp_timestep = 0
        self.interp_state = self.InterpState.IN_PROGRESS

        # logger.debug("Interpolation started.")

    def _interpolate_end(self):
        if self.interp_state != self.InterpState.END:
            return
        self.override_dof_pos = self.interp_target_pos.copy()
        if self.interp_pbar:
            self.interp_pbar.close()
            self.interp_pbar = None
        if self.interp_callback_end is not None:
            self.interp_callback_end()
            self.interp_callback_end = None
        self.interp_state = self.InterpState.IDLE
        self.interp_alpha = None

        # logger.debug("Interpolation ended.")

    def _interpolate_step(self):
        if self.interp_state != self.InterpState.IN_PROGRESS:
            return

        if self.interp_pbar:
            self.interp_pbar.set(self.interp_timestep)

        progress = min(self.interp_timestep / self.interp_durations[1], 1.0)

        # Enable one interpolation option.
        # Linear interpolation
        # alpha = progress
        # Quintic interpolation
        # alpha = ease(progress, "quintic")
        # Cubic interpolation
        alpha = ease(progress, "cubic")
        # Quartic interpolation
        # alpha = 8.0 * progress**4 if progress < 0.5 else 1.0 - 8.0 * (1.0 - progress)**4

        self.interp_alpha = alpha
        self.override_dof_pos = (1 - alpha) * self.interp_start_pos + alpha * self.interp_target_pos

        if self.interp_timestep < self.interp_durations[1]:
            self.interp_timestep += 1
        else:
            self.interp_state = self.InterpState.END

    # ---------------- T-pose round-trip state machine ----------------
    def _transition_target_pos(self, policy_id: int) -> np.ndarray:
        if policy_id == self.policy_loco_id:
            return np.asarray(self.loco_dof_pos, dtype=np.float32).copy()
        return np.asarray(self.policy_by_id(policy_id).get_init_dof_pos(), dtype=np.float32)

    def begin_roundtrip(self, target_policy_id: int):
        """Start a T-pose round trip. The loco policy balances the robot for the whole
        round trip (legs + waist roll/pitch stay under its control); the T-pose pose is
        applied to the arm/yaw-waist override indices. Assumes caller validated the switch."""
        # The loco policy must be the active policy for the whole round trip so the robot
        # stays balanced (e.g. coming from a mimic policy).
        if self.current_policy_id != self.policy_loco_id:
            self.set_policy(self.policy_loco_id)
        target = self.policy_by_id(target_policy_id)
        if target_policy_id != self.policy_loco_id:
            target.reset()
            self.warmup_policy_indices.add(target_policy_id)
        self._rt_target_policy_id = target_policy_id
        self.phase = "to_tpose"
        self._phase_step = 0
        self._phase_from = None
        self._phase_target = None
        self.interp_alpha = 0.0
        logger.info(f"T-pose round trip started -> target policy {target_policy_id} ({target.name})")

    def _roundtrip_step(self, env_data):
        if self.phase == "idle":
            return
        if self._phase_from is None:
            start_pos = self._last_pd_target if self._last_pd_target is not None else env_data.dof_pos
            self._phase_from = np.asarray(start_pos).copy()

        if self.phase == "to_tpose":
            alpha = ease(min(self._phase_step / self.to_tpose_steps, 1.0), self.easing)
            self.override_dof_pos = (1.0 - alpha) * self._phase_from + alpha * self.t_pose
            self.interp_alpha = alpha
            if self._phase_step >= self.to_tpose_steps:
                self._enter_phase("hold")
            else:
                self._phase_step += 1

        elif self.phase == "hold":
            self.override_dof_pos = self.t_pose.copy()
            self.interp_alpha = None
            if self._phase_step >= self.hold_steps:
                self._phase_from = self.t_pose.copy()
                self._phase_target = self._transition_target_pos(self._rt_target_policy_id)
                self._enter_phase("from_tpose")
            else:
                self._phase_step += 1

        elif self.phase == "from_tpose":
            alpha = ease(min(self._phase_step / self.from_tpose_steps, 1.0), self.easing)
            self.override_dof_pos = (1.0 - alpha) * self._phase_from + alpha * self._phase_target
            self.interp_alpha = alpha
            if self._phase_step >= self.from_tpose_steps:
                if self.current_policy_id != self._rt_target_policy_id:
                    self.set_policy(self._rt_target_policy_id)
                else:
                    self._start_crossfade()
                self._enter_phase("crossfade")
                self.interp_alpha = None
            else:
                self._phase_step += 1

        elif self.phase == "crossfade" and self._crossfade_from is None:
            self._enter_phase("idle")

    def _enter_phase(self, phase: str):
        self.phase = phase
        self._phase_step = 0
        logger.info(f"T-pose round trip phase: {phase}")

    def toggle_mimic_policy(self, delta: int):
        # only switch mimic policy if current policy is locomotion
        if self.current_policy_id != self.policy_loco_id:
            logger.warning("Cannot switch mimic policy when policy is mimic.")
            return
        if self.phase != "idle":
            logger.warning(f"Ignoring mimic policy toggle during T-pose transition (phase={self.phase}).")
            return

        self.policy_mimic_idx = (self.policy_mimic_idx + delta) % self.policy_mimic_num
        policy_id = self.policy_mimic_ids[self.policy_mimic_idx]
        policy_name = self.policy_by_id(policy_id).name
        logger.info(f"Switch mimic policy to {self.policy_mimic_idx}: {policy_name}")

    def switch_to_loco(self):
        if self.current_policy_id == self.policy_loco_id and self.interp_state == self.InterpState.IDLE and (
            not self.roundtrip_enabled or self.phase == "idle"
        ):
            logger.warning("Already in locomotion policy.")
            return
        if self.roundtrip_enabled:
            if self.phase != "idle":
                logger.warning(f"Switch to loco ignored: T-pose transition in progress (phase={self.phase}).")
                return
            self.begin_roundtrip(self.policy_loco_id)
            return
        if self.current_policy_id != self.policy_loco_id:
            self.policy_by_id(self.policy_loco_id).reset()
            self.warmup_policy_indices.add(self.policy_loco_id)
        self._interpolate_init(
            get_target_pos=lambda: self.loco_dof_pos,
            durations=self.DURATIONS_MIMIC_LOCO,
            callback_start=lambda: self.set_policy(self.policy_loco_id),
        )

    def switch_to_mimic(self):
        if self.current_policy_id != self.policy_loco_id:
            logger.warning("Already in mimic policy.")
            return
        policy_mimic_id = self.policy_mimic_ids[self.policy_mimic_idx]
        if self.roundtrip_enabled:
            if self.phase != "idle":
                logger.warning(f"Switch to mimic ignored: T-pose transition in progress (phase={self.phase}).")
                return
            self.begin_roundtrip(policy_mimic_id)
            return
        self.policy_by_id(policy_mimic_id).reset()
        self.warmup_policy_indices.add(policy_mimic_id)
        self._interpolate_init(
            get_target_pos=lambda: self.policy_by_id(policy_mimic_id).get_init_dof_pos(),
            durations=self.DURATIONS_LOCO_MIMIC,
            callback_end=lambda: self.set_policy(policy_mimic_id),
        )

    def step(self, env_data, ctrl_data):
        super().step(env_data, ctrl_data)
        if self.roundtrip_enabled:
            self._roundtrip_step(env_data)
        else:
            self._interpolate_step()


@pipeline_registry.register
class RlLocoMimicPipeline(RlMultiPolicyPipeline):
    cfg: RlLocoMimicPipelineCfg

    @property
    def policy(self) -> PolicyWrapper:
        return self.policy_manager.policy

    def __init__(self, cfg: RlLocoMimicPipelineCfg):
        # Skip RlMultiPolicyPipeline initialization
        Pipeline.__init__(self, cfg=cfg)

        env_class: type[Environment] = getattr(robojudo.environment, self.cfg.env.env_type)
        self.env: Environment = env_class(cfg_env=self.cfg.env, device=self.device)

        self.ctrl_manager = CtrlManager(cfg_ctrls=self.cfg.ctrl, env=self.env, device=self.device)

        # upper body override
        self.num_upper_body_dof = self.cfg.upper_dof_num
        if upper_dof_pos_default := self.cfg.upper_dof_pos_default:
            loco_dof_pos = self.env.default_pos.copy()
            loco_dof_pos[-self.num_upper_body_dof :] = upper_dof_pos_default
            self.loco_dof_pos = loco_dof_pos
        else:
            self.loco_dof_pos = self.env.default_pos
        if override_dof_indices := self.cfg.upper_dof_override_indices:
            self.override_dof_indices = override_dof_indices
        else:
            self.override_dof_indices = list(range(-self.num_upper_body_dof, 0))

        self.freq = self.cfg.loco_policy.freq
        self.dt = 1.0 / self.freq

        self.policy_manager = PolicyInterpManager(
            cfg_policy_loco=self.cfg.loco_policy,
            cfg_policies=self.cfg.mimic_policies,
            env=self.env,
            loco_dof_pos=self.loco_dof_pos,
            device=self.device,
            cfg=self.cfg,
            freq=self.freq,
        )
        self.env.update_dof_cfg(override_cfg=self.policy.cfg_action_dof)
        self.visualizer = self.env.visualizer

        self.policy_locomotion_mimic_flag = 0  # 0: locomotion, 1: mimic
        self._last_phase = "idle"
        self._start_roundtrip_pending = self.policy_manager.roundtrip_enabled
        self._pending_switch_cmd: str | None = None

        self.transition_logger: TransitionLogger | None = None
        self.self_check()
        self.reset()

        # Created after self_check so dry-run steps are not recorded.
        if self.cfg.transition_log.enabled:
            self.transition_logger = TransitionLogger(
                cfg=self.cfg.transition_log,
                joint_names=self.env.joint_names,
                control_dt=self.dt,
                fk_cfg=self.cfg.env.forward_kinematic,
                loco_policy_id=self.policy_manager.policy_loco_id,
                policy_names=[p.name for p in self.policy_manager.policies],
            )

    def _get_ref_dof_pos(self) -> np.ndarray | None:
        """Reference joint positions the active mimic policy is tracking, in env joint order."""
        if self.policy_manager.current_policy_id == self.policy_manager.policy_loco_id:
            return None
        command = getattr(self.policy.policy, "command", None)
        if not isinstance(command, dict) or "joint_pos" not in command:
            return None
        return self.policy.actions_adapter.fit(
            np.asarray(command["joint_pos"]), template=self.env.dof_cfg.default_pos
        )

    def _exec_switch_command(self, cmd: str):
        """Execute a policy-switch command immediately."""
        if cmd.startswith("[POLICY_SWITCH]"):
            switch_target = cmd.split(",")[1]
            if switch_target == "NEXT":
                self.policy_manager.toggle_mimic_policy(1)
            elif switch_target == "LAST":
                self.policy_manager.toggle_mimic_policy(-1)
        elif cmd == "[POLICY_LOCO]":
            self.policy_locomotion_mimic_flag = 0
            self.policy_manager.switch_to_loco()
        elif cmd == "[POLICY_MIMIC]":
            self.policy_locomotion_mimic_flag = 1
            self.policy_manager.switch_to_mimic()

    def _handle_switch_command(self, cmd: str):
        """Execute a switch command, or queue it while a T-pose round trip is in progress."""
        pm = self.policy_manager
        busy = getattr(pm, "roundtrip_enabled", False) and getattr(pm, "phase", "idle") != "idle"
        if busy:
            # Last requested switch wins; it is executed once the transition finishes.
            self._pending_switch_cmd = cmd
            logger.info(f"T-pose transition in progress ({pm.phase}); queued command {cmd}")
            return
        self._exec_switch_command(cmd)

    def _flush_pending_switch_command(self):
        if self._pending_switch_cmd is None:
            return
        pm = self.policy_manager
        if getattr(pm, "phase", "idle") != "idle":
            return
        cmd, self._pending_switch_cmd = self._pending_switch_cmd, None
        logger.info(f"Executing queued command: {cmd}")
        self._exec_switch_command(cmd)

    def post_step_callback(self, env_data, ctrl_data, extras, pd_target):
        self.timestep += 1

        commands = ctrl_data.get("COMMANDS", [])

        # Handle policy CALLBACK
        for callback in extras.get("CALLBACK", []):
            match callback:
                case "[MOTION_DONE]":
                    if self.policy_locomotion_mimic_flag == 1:
                        commands.append("[POLICY_LOCO]")
                        logger.info("Mimic motion done, switch to locomotion policy.")
                        if self.transition_logger is not None:
                            self.transition_logger.record_late_command("[POLICY_LOCO]", source="MOTION_DONE")

        for command in commands:
            match command:
                case "[SHUTDOWN]":
                    logger.warning("Emergency shutdown!")
                    self.env.shutdown()
                case "[SIM_REBORN]":
                    if hasattr(self.env, "reborn"):
                        logger.warning("Simulation Env reborn!")
                        self.env.reborn()  # pyright: ignore[reportAttributeAccessIssue]
                case cmd if cmd.startswith("[POLICY_SWITCH]") or cmd in ("[POLICY_LOCO]", "[POLICY_MIMIC]"):
                    self._handle_switch_command(cmd)

        self.ctrl_manager.post_step_callback(ctrl_data)

        self.policy.post_step_callback(commands)
        if self.visualizer is not None:
            # extras was produced by the policy that was active at observation time; if a
            # command in this callback switched policies, it may not match the new policy.
            try:
                self.policy.debug_viz(self.visualizer, env_data, ctrl_data, extras)
            except Exception:
                logger.debug("debug_viz skipped (extras/policy mismatch after switch)")

        # # Handle policy switch after step to avoid mid-step change
        self.policy_manager.step(env_data, ctrl_data)
        new_phase = getattr(self.policy_manager, "phase", "idle")
        if new_phase != self._last_phase:
            if self.transition_logger is not None:
                self.transition_logger.record_phase(new_phase)
            self._last_phase = new_phase
        self._flush_pending_switch_command()

        self.safety_check()
        if self.cfg.debug.log_obs:
            self.debug_logger.log(
                env_data=env_data,
                ctrl_data=ctrl_data,
                extras=extras,
                pd_target=pd_target,
                timestep=self.timestep,
            )

    def step(self, dry_run=False):
        self.env.update()
        env_data = self.env.get_data()

        if self._start_roundtrip_pending:
            self._start_roundtrip_pending = False
            logger.info("Run start: entering T-pose round trip before control handover")
            self.policy_manager.begin_roundtrip(self.policy_manager.current_policy_id)

        ctrl_data = self.ctrl_manager.get_ctrl_data(env_data)

        commands = ctrl_data.get("COMMANDS", [])
        if len(commands) > 0:
            logger.info(f"{'=' * 10} COMMANDS {'=' * 10}\n{commands}")

        pm = self.policy_manager
        is_loco = pm.current_policy_id == pm.policy_loco_id
        if is_loco:
            ctrl_data["ref_dof_pos"] = self.policy.obs_adapter.fit(pm.override_dof_pos)

        obs, extras = self.policy.get_observation(env_data, ctrl_data)
        # Read before get_pd_target: the policy advances its command there.
        ref_dof_pos = self._get_ref_dof_pos() if self.transition_logger is not None else None

        pd_target = self.policy.get_pd_target(obs)
        if is_loco:
            pd_target[self.override_dof_indices] = pm.override_dof_pos[self.override_dof_indices]
        pd_target = pm.blend_pd_target(pd_target)

        if self.transition_logger is not None and not dry_run:
            self.transition_logger.record_step(
                env_data=env_data,
                pd_target=pd_target,
                policy_id=self.policy_manager.current_policy_id,
                interp_alpha=self.policy_manager.interp_alpha,
                ref_dof_pos=ref_dof_pos,
                commands=commands,
            )

        if not dry_run:
            self.env.step(pd_target, extras.get("hand_pose", None))
            pm.record_pd_target(pd_target)

        self.post_step_callback(env_data, ctrl_data, extras, pd_target)

    def prepare(self):
        init_motor_angle = self.loco_dof_pos.copy()
        super().prepare(init_motor_angle=init_motor_angle)


if __name__ == "__main__":
    pass
