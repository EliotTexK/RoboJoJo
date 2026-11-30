"""Transition data logger: records raw signals around policy switches, online in the control loop.

This module only records data. It computes no metrics and applies no evaluation windows;
offline metric scripts read its output (see "Output format" below).

Recorded per control step:
    t               (T,)        s       sim time = step * control_dt
    wall_time       (T,)        s       time.time(), for real-robot timing checks
    policy_id       (T,)        int     active policy (0 = locomotion)
    interp_alpha    (T,)        [0, 1]  interpolation weight, NaN when no interpolation is active
    dof_pos         (T, J)      rad     measured joint positions          (env joint order)
    dof_vel         (T, J)      rad/s   measured joint velocities         (env joint order)
    pd_target       (T, J)      rad     joint position targets sent       (env joint order)
    base_pos        (T, 3)      m       NaN if the env has no base position
    base_quat       (T, 4)      xyzw
    body_pos        (T, B, 3)   m       actual body positions (FK of measured joints at the measured root pose)
    ref_body_pos    (T, B, 3)   m       reference body positions (FK of the mimic reference joints at the
                                        robot's measured root pose, so it is root-relative); NaN when not in mimic
    ref_dof_pos     (T, J)      rad     mimic reference joint positions; NaN when not in mimic
    fallen          (T,)        bool    base tilt > fall_tilt_rad (same criterion as the pipeline safety check)

Events (events.json), derived from state changes:
    CMD          a switch command arrived ("[POLICY_LOCO]" / "[POLICY_MIMIC]"); "source": "MOTION_DONE"
                 when the pipeline issued it automatically at the end of a motion
    INTERP_START interpolation weight became active
    INTERP_END   interpolation weight became inactive
    HANDOVER     active policy changed (from -> to); this is the switching timestamp
    FALL         fallen flag rose

Output format: <base_path>/transition_<yymmdd-HHMMSS>[_<tag>]/{meta.json, data.npz, events.json}
"""

import atexit
import json
import logging
import time
from pathlib import Path

import numpy as np

from robojudo.tools.kinematics import MujocoKinematics
from robojudo.tools.tool_cfgs import ForwardKinematicCfg, TransitionLogCfg
from robojudo.utils.util_func import get_gravity_orientation

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SWITCH_COMMANDS = ("[POLICY_LOCO]", "[POLICY_MIMIC]")


class TransitionLogger:
    def __init__(
        self,
        cfg: TransitionLogCfg,
        joint_names: list[str],
        control_dt: float,
        fk_cfg: ForwardKinematicCfg | None,
        loco_policy_id: int = 0,
        policy_names: list[str] | None = None,
    ):
        self.cfg = cfg
        self.joint_names = list(joint_names)
        self.control_dt = control_dt
        self.loco_policy_id = loco_policy_id
        self.policy_names = policy_names or []

        # Own FK instance: never touches the env's kinematics state.
        self.kinematics = None
        self.body_names: list[str] = []
        if fk_cfg is not None:
            self.kinematics = MujocoKinematics(cfg=fk_cfg.model_copy(update={"debug_viz": False}))
            self.body_names = list(self.kinematics.body_names)
            # env joint order -> kinematics joint order
            self._fk_index = [self.joint_names.index(n) for n in self.kinematics.joint_names]
        else:
            logger.warning("[TransitionLogger] No forward kinematics configured: body positions will be NaN.")

        self._rows: dict[str, list] = {k: [] for k in self._keys()}
        self._events: list[dict] = []
        self._step = 0
        self._last_policy_id: int | None = None
        self._last_interp_active = False
        self._last_fallen = False
        self._saved_path: Path | None = None

        atexit.register(self.save)

    @staticmethod
    def _keys():
        return (
            "t", "wall_time", "policy_id", "interp_alpha", "dof_pos", "dof_vel", "pd_target",
            "base_pos", "base_quat", "body_pos", "ref_body_pos", "ref_dof_pos", "fallen",
        )  # fmt: skip

    # ------------------------------------------------------------------ recording
    def _fk(self, joint_pos_env, base_pos, base_quat) -> np.ndarray:
        nb = len(self.body_names)
        if self.kinematics is None or base_pos is None:
            return np.full((nb, 3), np.nan, dtype=np.float32)
        info = self.kinematics.forward(
            joint_pos=np.asarray(joint_pos_env, dtype=np.float64)[self._fk_index],
            base_pos=np.asarray(base_pos, dtype=np.float64),
            base_quat=np.asarray(base_quat, dtype=np.float64),
        )
        return np.stack([info[n]["pos"] for n in self.body_names]).astype(np.float32)

    def record_step(
        self,
        env_data,
        pd_target: np.ndarray,
        policy_id: int,
        interp_alpha: float | None,
        ref_dof_pos: np.ndarray | None,
        commands: list[str] | None = None,
    ):
        """Record one control step. env_data is the state the pd_target was computed from."""
        t = self._step * self.control_dt
        nj = len(self.joint_names)

        dof_pos = np.asarray(env_data.dof_pos, dtype=np.float32)
        base_quat = np.asarray(env_data.base_quat, dtype=np.float32)
        base_pos = env_data.base_pos
        base_pos_arr = np.full(3, np.nan, np.float32) if base_pos is None else np.asarray(base_pos, np.float32)

        in_mimic = policy_id != self.loco_policy_id and ref_dof_pos is not None
        if in_mimic:
            ref = np.asarray(ref_dof_pos, dtype=np.float32)
            ref_body = self._fk(ref, base_pos, base_quat)
        else:
            ref = np.full(nj, np.nan, np.float32)
            ref_body = np.full((len(self.body_names), 3), np.nan, np.float32)

        gravity = get_gravity_orientation(base_quat)
        tilt = float(np.arccos(np.clip(-gravity[2], -1.0, 1.0)))
        fallen = tilt > self.cfg.fall_tilt_rad
        alpha = np.nan if interp_alpha is None else float(interp_alpha)

        row = {
            "t": t,
            "wall_time": time.time(),
            "policy_id": int(policy_id),
            "interp_alpha": alpha,
            "dof_pos": dof_pos,
            "dof_vel": np.asarray(env_data.dof_vel, dtype=np.float32),
            "pd_target": np.asarray(pd_target, dtype=np.float32),
            "base_pos": base_pos_arr,
            "base_quat": base_quat,
            "body_pos": self._fk(dof_pos, base_pos, base_quat),
            "ref_body_pos": ref_body,
            "ref_dof_pos": ref,
            "fallen": fallen,
        }
        for k, v in row.items():
            self._rows[k].append(v)

        # ---- events from state changes ----
        for cmd in commands or []:
            if cmd in SWITCH_COMMANDS:
                self._event(t, "CMD", command=cmd)
        interp_active = interp_alpha is not None
        if interp_active and not self._last_interp_active:
            self._event(t, "INTERP_START")
        elif not interp_active and self._last_interp_active:
            self._event(t, "INTERP_END")
        if self._last_policy_id is not None and policy_id != self._last_policy_id:
            self._event(t, "HANDOVER", **{"from": self._last_policy_id, "to": int(policy_id)})
        if fallen and not self._last_fallen:
            self._event(t, "FALL", tilt=tilt)

        self._last_interp_active = interp_active
        self._last_policy_id = int(policy_id)
        self._last_fallen = fallen
        self._step += 1

    def record_late_command(self, command: str, source: str):
        """Log a switch command the pipeline issued after the step was recorded (e.g. on [MOTION_DONE]).

        It is acted on in the same step's post-step callback, so it is stamped on the last recorded step.
        """
        if self._step == 0:
            return
        step = self._step - 1
        self._event(step * self.control_dt, "CMD", step=step, command=command, source=source)

    def record_phase(self, phase: str):
        """Log a T-pose round-trip phase change (to_tpose / hold / from_tpose / crossfade / idle)."""
        self._event(self._step * self.control_dt, "PHASE", phase=phase)

    def _event(self, t: float, kind: str, step: int | None = None, **info):
        step = self._step if step is None else step
        self._events.append({"step": step, "t": t, "type": kind, **info})
        logger.debug(f"[TransitionLogger] {kind} @ {t:.3f}s {info}")

    # ------------------------------------------------------------------ saving
    def save(self) -> Path | None:
        """Write everything recorded so far. Safe to call repeatedly; later calls overwrite."""
        if self._step == 0:
            return None
        if self._saved_path is None:
            name = "transition_" + time.strftime("%y%m%d-%H%M%S")
            if self.cfg.tag:
                name += f"_{self.cfg.tag}"
            self._saved_path = Path(self.cfg.base_path) / name
            self._saved_path.mkdir(parents=True, exist_ok=True)
        path = self._saved_path

        arrays = {k: np.asarray(v) for k, v in self._rows.items()}
        np.savez_compressed(path / "data.npz", **arrays)
        with open(path / "events.json", "w") as f:
            json.dump(self._events, f, indent=2)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "tag": self.cfg.tag,
            "control_dt": self.control_dt,
            "num_steps": self._step,
            "joint_names": self.joint_names,
            "body_names": self.body_names,
            "loco_policy_id": self.loco_policy_id,
            "policy_names": self.policy_names,
            "fall_tilt_rad": self.cfg.fall_tilt_rad,
            "ref_body_pos_frame": "FK of reference joints at the robot's measured root pose",
            **self.cfg.meta,
        }
        with open(path / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"[TransitionLogger] saved {self._step} steps, {len(self._events)} events -> {path}")
        return path
