"""Continuous sequential playback: loco -> mimic[0] -> loco -> mimic[1] -> ... -> loco, then stop.

Uses the loco-mimic round trip (T-pose by default) between every segment. The loco policy
runs between motions (walk/stand in place). A mimic segment ends when the policy emits
[MOTION_DONE] (or `mimic_timeout_s` elapses, as a safety net), then the robot returns to
loco before the next mimic policy starts.
"""

import logging

from robojudo.pipeline import pipeline_registry
from robojudo.pipeline.pipeline_cfgs import RlContinuousPipelineCfg
from robojudo.pipeline.rl_loco_mimic_pipeline import RlLocoMimicPipeline

logger = logging.getLogger(__name__)


@pipeline_registry.register
class RlContinuousPipeline(RlLocoMimicPipeline):
    cfg: RlContinuousPipelineCfg

    def __init__(self, cfg: RlContinuousPipelineCfg):
        # Initialized before super().__init__() because self-check runs dry-run steps that reach post_step_callback.
        self.seq_next_idx = 0
        self.seq_state = "loco"  # "loco" (dwelling) | "done"
        self._dwell_steps = 0
        self._mimic_steps = 0
        self._mimic_in_flight = False
        self._seq_ready = False
        super().__init__(cfg)
        self.seq_next_idx = 0
        self.seq_state = "loco"
        self._dwell_steps = 0
        self._mimic_steps = 0
        self._mimic_in_flight = False
        self._dwell_steps_target = max(1, round(self.cfg.loco_dwell_s * self.freq))
        self._mimic_timeout_steps = max(1, round(self.cfg.mimic_timeout_s * self.freq)) if self.cfg.mimic_timeout_s > 0 else None
        self._seq_ready = True
        logger.info(
            f"Continuous playback armed: {len(self.policy_manager.policy_mimic_ids)} mimic policies, "
            f"dwell {self.cfg.loco_dwell_s}s between motions"
        )

    def post_step_callback(self, env_data, ctrl_data, extras, pd_target):
        super().post_step_callback(env_data, ctrl_data, extras, pd_target)
        self._sequence_step()

    def _sequence_step(self):
        if not getattr(self, "_seq_ready", False):
            return  # still inside __init__ / self-check dry runs
        if self.seq_state == "done":
            return
        pm = self.policy_manager
        if getattr(pm, "phase", "idle") != "idle":
            return  # mid round trip; wait

        if pm.current_policy_id == pm.policy_loco_id:
            if self._mimic_in_flight:
                # A mimic motion just finished and the robot is back in loco.
                self._mimic_in_flight = False
                self._dwell_steps = 0
                if self.seq_next_idx >= len(pm.policy_mimic_ids):
                    self.seq_state = "done"
                    logger.info("Continuous playback complete — holding loco policy. Ctrl-C to exit.")
                    return
            self._dwell_steps += 1
            if self._dwell_steps >= self._dwell_steps_target:
                self._dwell_steps = 0
                self._start_next_mimic()
        else:
            # Mimic policy is active and idle (motion running).
            self._mimic_steps += 1
            if self._mimic_timeout_steps is not None and self._mimic_steps >= self._mimic_timeout_steps:
                logger.warning(f"Mimic motion timed out after {self.cfg.mimic_timeout_s}s; switching back to loco.")
                self.policy_locomotion_mimic_flag = 0
                pm.switch_to_loco()

    def _start_next_mimic(self):
        pm = self.policy_manager
        if self.seq_next_idx >= len(pm.policy_mimic_ids):
            self.seq_state = "done"
            logger.info("Continuous playback complete — holding loco policy. Ctrl-C to exit.")
            return
        policy_id = pm.policy_mimic_ids[self.seq_next_idx]
        name = pm.policy_by_id(policy_id).name
        logger.info(f"Continuous playback: starting mimic {self.seq_next_idx + 1}/{len(pm.policy_mimic_ids)}: {name}")
        pm.policy_mimic_idx = self.seq_next_idx
        self.seq_next_idx += 1
        self._mimic_steps = 0
        self._mimic_in_flight = True
        pm.switch_to_mimic()
