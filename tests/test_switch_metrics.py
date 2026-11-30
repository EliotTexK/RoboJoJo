"""Tests for scripts/compute_switch_metrics.py on synthetic logs with known answers.

Run:  python tests/test_switch_metrics.py      (or with pytest, if installed)
"""

import importlib.util
import json
import math
import tempfile
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "compute_switch_metrics", Path(__file__).resolve().parents[1] / "scripts" / "compute_switch_metrics.py"
)
csm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csm)

DT, J, B = 0.02, 4, 3
UPRIGHT = np.array([0.0, 0.0, 0.0, 1.0])
ROLL_80DEG = np.array([np.sin(0.7), 0.0, 0.0, np.cos(0.7)])  # 1.4 rad tilt


def make_trial(n=300, method="linear", events=None, policy_id=None, alpha=None, **overrides) -> csm.Trial:
    """Robot standing still in loco; switch to mimic at step 100 (handover 150), back at 250 (handover 260)."""
    t = np.arange(n) * DT
    if policy_id is None:
        policy_id = np.zeros(n, int)
        policy_id[150:260] = 1
    if alpha is None:
        alpha = np.full(n, np.nan)
        alpha[101:151] = np.linspace(0, 1, 50)
    data = {
        "t": t,
        "policy_id": policy_id,
        "interp_alpha": alpha,
        "dof_pos": np.zeros((n, J)),
        "dof_vel": np.zeros((n, J)),
        "pd_target": np.zeros((n, J)),
        "base_pos": np.tile([0.0, 0.0, 0.78], (n, 1)),
        "base_quat": np.tile(UPRIGHT, (n, 1)),
        "body_pos": np.zeros((n, B, 3)),
        "ref_body_pos": np.where((policy_id != 0)[:, None, None], 0.0, np.nan) * np.ones((n, B, 3)),
        "fallen": np.zeros(n, bool),
    }
    data.update(overrides)
    if events is None:
        events = [
            {"step": 100, "type": "CMD", "command": "[POLICY_MIMIC]"},
            {"step": 150, "type": "HANDOVER", "from": 0, "to": 1},
            {"step": 250, "type": "CMD", "command": "[POLICY_LOCO]"},
            {"step": 260, "type": "HANDOVER", "from": 1, "to": 0},
        ]
    meta = {"schema_version": 1, "method": method, "control_dt": DT, "loco_policy_id": 0,
            "policy_names": ["Loco", "Dance"], "body_names": ["pelvis", "a", "b"]}  # fmt: skip
    return csm.Trial(path=Path(f"synthetic_{method}"), meta=meta, data=data, events=events)


def run(trial, t_post=0.5, t_track=1.0):
    return csm.extract_transitions(trial, t_post, t_track, fall_tilt=1.0, body_idx=[1, 2])


def test_still_robot_is_all_zero():
    trs = run(make_trial())
    assert [t.status for t in trs] == ["valid", "valid"]
    lm, ml = trs
    assert lm.direction == "loco->mimic" and ml.direction == "mimic->loco"
    assert lm.success and ml.success
    assert lm.MJA == 0 and lm.RJJ == 0 and lm.MAR == 0 and lm.MPJPE == 0
    assert math.isnan(ml.MPJPE)  # no reference after going back to loco
    assert lm.t_cmd == 100 * DT and lm.t_handover == 150 * DT


def test_action_rate_step():
    pd = np.zeros((300, J))
    pd[150:, 2] = 0.1  # 0.1 rad jump at the handover
    lm, _ = run(make_trial(pd_target=pd))
    assert np.isclose(lm.MAR, 0.1 / DT)


def test_constant_acceleration():
    a = 3.0
    vel = np.tile((np.arange(300) * DT * a)[:, None], (1, J))
    lm, _ = run(make_trial(dof_vel=vel))
    assert np.isclose(lm.MJA, a)
    assert np.isclose(lm.RJJ, 0.0, atol=1e-6)


def test_jerk_of_acceleration_step():
    acc = np.zeros(300)
    acc[120:] = 2.0  # acceleration jumps 0 -> 2 at step 120: one jerk sample of 2/dt
    vel = np.tile((np.cumsum(acc) * DT)[:, None], (1, J))
    lm, _ = run(make_trial(dof_vel=vel))
    w = 150 + int(round(0.5 / DT)) - 100 + 1  # window length in steps
    assert np.isclose(lm.RJJ, np.sqrt((2.0 / DT) ** 2 / w))


def test_fall_in_window_fails_transition():
    quat = np.tile(UPRIGHT, (300, 1))
    quat[160:] = ROLL_80DEG
    lm, _ = run(make_trial(base_quat=quat))
    assert lm.success is False
    agg = csm.aggregate([lm])
    assert agg["TSR"][0] == 0 and agg["MJA"][2] == 0  # failures excluded from MJA stats


def test_mpjpe_excludes_root():
    ref = np.full((300, B, 3), np.nan)
    ref[150:260] = 0.0
    ref[150:260, 1:, 0] = 0.01  # 10 mm offset on non-root bodies
    ref[150:260, 0, 0] = 1.0  # huge root offset must be ignored
    lm, _ = run(make_trial(ref_body_pos=ref))
    assert np.isclose(lm.MPJPE, 10.0)


def test_interrupted_and_ignored_commands():
    events = make_trial().events + [
        {"step": 200, "type": "CMD", "command": "[POLICY_MIMIC]"},  # in mimic -> ignored by the pipeline
        {"step": 262, "type": "CMD", "command": "[POLICY_MIMIC]"},  # in loco, during interp -> interrupts mimic->loco
    ]
    trs = run(make_trial(events=sorted(events, key=lambda e: e["step"])))
    assert [t.status for t in trs] == ["valid", "interrupted"]


def test_loco_command_ignored_when_idle_in_loco():
    events = [{"step": 20, "type": "CMD", "command": "[POLICY_LOCO]"}] + make_trial().events
    trs = run(make_trial(events=events))
    assert [t.status for t in trs] == ["valid", "valid"]


def test_overlapping_and_truncated():
    # mimic->loco command 4 steps after the loco->mimic handover: the first is interrupted, the second overlaps
    events = [
        {"step": 100, "type": "CMD", "command": "[POLICY_MIMIC]"},
        {"step": 150, "type": "HANDOVER", "from": 0, "to": 1},
        {"step": 154, "type": "CMD", "command": "[POLICY_LOCO]"},
        {"step": 180, "type": "HANDOVER", "from": 1, "to": 0},
    ]
    pid = np.zeros(300, int)
    pid[150:180] = 1
    trs = run(make_trial(events=events, policy_id=pid))
    assert [t.status for t in trs] == ["interrupted", "overlapping"]
    # log ends 0.2 s after the last handover, window needs 0.5 s
    trs = run(make_trial(n=270))
    assert trs[1].status == "truncated"


def test_wilson_and_end_to_end_table():
    lo, hi = csm.wilson_ci(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.75
    with tempfile.TemporaryDirectory() as tmp:
        for method in ("linear", "cubic"):
            tr = make_trial(method=method)
            p = Path(tmp) / f"transition_x_{method}"
            p.mkdir()
            np.savez(p / "data.npz", **tr.data)
            (p / "events.json").write_text(json.dumps(tr.events))
            (p / "meta.json").write_text(json.dumps(tr.meta))
        out = Path(tmp) / "table.md"
        csm.main([tmp, "--t-post", "0.5", "--out", str(out), "--per-transition", str(Path(tmp) / "rows.csv")])
        text = out.read_text()
        assert text.index("| linear") < text.index("| cubic")  # default order: hard, linear, cubic, ...
        assert "100.0" in text and (Path(tmp) / "rows.csv").read_text().count("\n") == 5


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
