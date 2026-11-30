"""Offline policy-switch metrics from TransitionLogger output.

Reads every transition log under the given paths (folders holding meta.json / data.npz / events.json,
as written by robojudo/tools/transition_logger.py), cuts out each policy switch, computes per-transition
metrics and aggregates them per switching method.

Depends on numpy only: no robojudo, no MuJoCo.

Metrics (per transition)
    MJA    Max Joint Acceleration   rad/s^2  max |d(dof_vel)/dt| over joints and the transition window
    RJJ    RMS Joint Jerk           rad/s^3  RMS of d^2(dof_vel)/dt^2 over joints and the transition window
    MAR    Max Action Rate          rad/s    max_t ||pd_target[t] - pd_target[t-1]||_inf / dt over the window
    TSR    Transition Success Rate  %        share of transitions with no fall from command to window end
    MPJPE  Mean Per-Joint Pos. Err. mm       mean |body_pos - ref_body_pos| over bodies (root excluded),
                                             first --t-track seconds after a loco->mimic handover

Transition window: [switch command, handover + --t-post].
A transition is excluded (and counted as such) when
    - interrupted: another switch command the pipeline acts on arrives inside its window (a new or restarted
      transition). Commands the pipeline ignores do not count: "[POLICY_MIMIC]" while already in mimic,
      "[POLICY_LOCO]" while in loco with no interpolation running;
    - overlapping: its command arrived before the previous transition's window ended (not from steady state);
    - truncated: the log ends before the window does;
    - fallen_before: the robot was already fallen when the command arrived.
MJA / RJJ / MAR / MPJPE are aggregated over successful transitions only; TSR over all valid ones.

Usage
    python scripts/compute_switch_metrics.py logs/transition
    python scripts/compute_switch_metrics.py logs/transition --t-post 1.0 --t-track 2.0 \
        --format latex --out results.tex --per-transition transitions.csv
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SUPPORTED_SCHEMA = {1}
DEFAULT_ORDER = ["hard", "linear", "cubic", "quintic", "proposed"]
LOCO_CMD, MIMIC_CMD = "[POLICY_LOCO]", "[POLICY_MIMIC]"


# ============================================================================ data loading
@dataclass
class Trial:
    path: Path
    meta: dict
    data: dict
    events: list

    @property
    def method(self) -> str:
        return str(self.meta.get("method") or self.meta.get("tag") or "unknown")

    @property
    def dt(self) -> float:
        return float(self.meta["control_dt"])

    @property
    def loco_id(self) -> int:
        return int(self.meta.get("loco_policy_id", 0))


def load_trial(path: Path) -> Trial:
    meta = json.loads((path / "meta.json").read_text())
    version = meta.get("schema_version")
    if version not in SUPPORTED_SCHEMA:
        raise ValueError(f"{path}: unsupported schema_version {version} (supported: {sorted(SUPPORTED_SCHEMA)})")
    with np.load(path / "data.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    events = json.loads((path / "events.json").read_text())
    return Trial(path=path, meta=meta, data=data, events=events)


def find_trials(paths: list[Path]) -> list[Path]:
    found = []
    for p in paths:
        if (p / "meta.json").is_file():
            found.append(p)
        else:
            found.extend(sorted(m.parent for m in p.rglob("meta.json")))
    return found


# ============================================================================ signal metrics
def tilt_from_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    """Angle between the base z-axis and world z (rad). Same criterion as the pipeline safety check."""
    x, y = quat[..., 0], quat[..., 1]
    return np.arccos(np.clip(1.0 - 2.0 * (x**2 + y**2), -1.0, 1.0))


def joint_acc(dof_vel: np.ndarray, dt: float) -> np.ndarray:
    """Backward difference; acc[i] = (v[i] - v[i-1]) / dt, acc[0] = NaN. Shape (T, J)."""
    acc = np.full_like(dof_vel, np.nan, dtype=np.float64)
    acc[1:] = np.diff(dof_vel.astype(np.float64), axis=0) / dt
    return acc


def joint_jerk(dof_vel: np.ndarray, dt: float) -> np.ndarray:
    """jerk[i] = (acc[i] - acc[i-1]) / dt, first two rows NaN. Shape (T, J)."""
    acc = joint_acc(dof_vel, dt)
    jerk = np.full_like(acc, np.nan)
    jerk[2:] = np.diff(acc[1:], axis=0) / dt
    return jerk


def action_rate(pd_target: np.ndarray, dt: float) -> np.ndarray:
    """rate[i] = ||pd[i] - pd[i-1]||_inf / dt, rate[0] = NaN. Shape (T,)."""
    rate = np.full(pd_target.shape[0], np.nan)
    rate[1:] = np.abs(np.diff(pd_target.astype(np.float64), axis=0)).max(axis=1) / dt
    return rate


def mpjpe_mm(body_pos: np.ndarray, ref_body_pos: np.ndarray, body_idx: list[int]) -> float:
    """Mean over steps and selected bodies of the Euclidean error, in mm. NaN reference rows are skipped."""
    err = np.linalg.norm(body_pos[:, body_idx] - ref_body_pos[:, body_idx], axis=-1)  # (T, B)
    err = err[np.isfinite(err).all(axis=1)]
    return float(err.mean() * 1000.0) if err.size else math.nan


# ============================================================================ transitions
@dataclass
class Transition:
    method: str
    log: str
    direction: str  # "loco->mimic" | "mimic->loco"
    policy: str  # name of the mimic policy involved
    t_cmd: float
    t_handover: float
    status: str  # "valid" | "interrupted" | "overlapping" | "truncated" | "fallen_before" | "no_command"
    success: bool | None = None
    MJA: float = math.nan
    RJJ: float = math.nan
    MAR: float = math.nan
    MPJPE: float = math.nan
    extra: dict = field(default_factory=dict)


def extract_transitions(trial: Trial, t_post: float, t_track: float, fall_tilt: float, body_idx: list[int]):
    d, dt = trial.data, trial.dt
    t = d["t"]
    n = len(t)
    names = trial.meta.get("policy_names", [])
    cmds = [e for e in trial.events if e["type"] == "CMD"]
    handovers = [e for e in trial.events if e["type"] == "HANDOVER"]

    tilt = tilt_from_quat_xyzw(d["base_quat"].astype(np.float64))
    fallen = tilt > fall_tilt
    acc = joint_acc(d["dof_vel"], dt)
    jerk = joint_jerk(d["dof_vel"], dt)
    rate = action_rate(d["pd_target"], dt)

    # Commands the pipeline acts on (PolicyInterpManager): "[POLICY_MIMIC]" only while in loco;
    # "[POLICY_LOCO]" unless already in loco with no interpolation running. Everything else is a no-op.
    pid, alpha = d["policy_id"], d["interp_alpha"]

    def effective(c):
        s = min(int(c["step"]), n - 1)
        in_loco = pid[s] == trial.loco_id
        if c["command"] == MIMIC_CMD:
            return bool(in_loco)
        return not (in_loco and np.isnan(alpha[s]))

    eff_cmds = [c for c in cmds if effective(c)]

    out = []
    prev_handover_step, prev_window_end = -1, -1
    for h in handovers:
        to_mimic = h["to"] != trial.loco_id
        direction = "loco->mimic" if to_mimic else "mimic->loco"
        mimic_id = h["to"] if to_mimic else h["from"]
        policy = names[mimic_id] if 0 <= mimic_id < len(names) else str(mimic_id)
        own_cmd = MIMIC_CMD if to_mimic else LOCO_CMD
        i_h = int(h["step"])
        i_end = i_h + int(round(t_post / dt))

        # the command that started this transition: first effective own-type command since the previous handover
        starters = [c for c in eff_cmds if prev_handover_step < c["step"] <= i_h and c["command"] == own_cmd]
        tr = Transition(
            method=trial.method, log=trial.path.name, direction=direction, policy=policy,
            t_cmd=math.nan, t_handover=float(t[i_h]), status="valid",
        )  # fmt: skip
        overlap_limit = prev_window_end
        prev_handover_step, prev_window_end = i_h, i_end
        if not starters:
            tr.status = "no_command"
            out.append(tr)
            continue
        i_cmd = int(starters[0]["step"])
        tr.t_cmd = float(t[i_cmd])

        if any(i_cmd < c["step"] <= i_end for c in eff_cmds):
            tr.status = "interrupted"  # another switch (re)started inside this window
        elif i_cmd <= overlap_limit:
            tr.status = "overlapping"  # started before the previous transition's window ended
        elif i_end >= n:
            tr.status = "truncated"
        elif fallen[i_cmd]:
            tr.status = "fallen_before"
        if tr.status != "valid":
            out.append(tr)
            continue

        w = slice(i_cmd, i_end + 1)
        tr.success = not bool(fallen[w].any())
        tr.MJA = float(np.nanmax(np.abs(acc[w])))
        tr.RJJ = float(np.sqrt(np.nanmean(jerk[w] ** 2)))
        tr.MAR = float(np.nanmax(rate[w]))
        if to_mimic:
            i_track = min(i_h + int(round(t_track / dt)), n - 1)
            tr.MPJPE = mpjpe_mm(d["body_pos"][i_h : i_track + 1], d["ref_body_pos"][i_h : i_track + 1], body_idx)
        tr.extra = {"window_s": float(t[i_end] - t[i_cmd]), "max_tilt_rad": float(tilt[w].max())}
        out.append(tr)
    return out


# ============================================================================ aggregation
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def aggregate(transitions: list[Transition]) -> dict:
    valid = [t for t in transitions if t.status == "valid"]
    ok = [t for t in valid if t.success]
    k, n = len(ok), len(valid)
    lo, hi = wilson_ci(k, n)

    def stat(key):
        vals = np.array([getattr(t, key) for t in ok], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return (math.nan, math.nan, 0)
        return (float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else 0.0, int(vals.size))

    excluded = {}
    for t in transitions:
        if t.status != "valid":
            excluded[t.status] = excluded.get(t.status, 0) + 1
    return {
        "n_valid": n,
        "n_success": k,
        "TSR": (100 * k / n if n else math.nan, 100 * lo, 100 * hi),
        "MJA": stat("MJA"),
        "RJJ": stat("RJJ"),
        "MAR": stat("MAR"),
        "MPJPE": stat("MPJPE"),
        "excluded": excluded,
    }


# ============================================================================ formatting
COLUMNS = [("MJA", "MJA ↓", "rad/s²"), ("RJJ", "RJJ ↓", "rad/s³"), ("MAR", "MAR ↓", "rad/s"),
           ("TSR", "TSR ↑", "%"), ("MPJPE", "MPJPE ↓", "mm")]  # fmt: skip


def fmt_cell(key, agg, latex=False):
    pm = r" $\pm$ " if latex else " ± "
    if key == "TSR":
        v, lo, hi = agg["TSR"]
        return "—" if math.isnan(v) else f"{v:.1f} [{lo:.0f}, {hi:.0f}]"
    mean, std, n = agg[key]
    if n == 0:
        return "—"
    digits = 1 if key in ("MJA", "RJJ", "MPJPE") else 2
    return f"{mean:.{digits}f}{pm}{std:.{digits}f}"


def render(results: dict, methods: list[str], directions: list[str], fmt: str) -> str:
    lines = []
    for direction in directions:
        rows = [(m, results[(m, direction)]) for m in methods if (m, direction) in results]
        if not rows:
            continue
        if fmt == "latex":
            lines += [f"% {direction}", r"\begin{tabular}{l" + "c" * (len(COLUMNS) + 1) + "}", r"\toprule"]
            head = ["Method"] + [c[1].replace("↓", r"$\downarrow$").replace("↑", r"$\uparrow$") for c in COLUMNS]
            lines.append(" & ".join(head + ["N"]) + r" \\")
            lines.append(r"\midrule")
            for m, agg in rows:
                cells = [fmt_cell(c[0], agg, latex=True) for c in COLUMNS]
                lines.append(" & ".join([m] + cells + [f"{agg['n_success']}/{agg['n_valid']}"]) + r" \\")
            lines += [r"\bottomrule", r"\end{tabular}", ""]
        else:
            lines.append(f"### {direction}")
            lines.append("")
            head = ["Method"] + [f"{c[1]} ({c[2]})" for c in COLUMNS] + ["N ok/valid", "excluded"]
            lines.append("| " + " | ".join(head) + " |")
            lines.append("|" + "---|" * len(head))
            for m, agg in rows:
                excl = ", ".join(f"{k}: {v}" for k, v in sorted(agg["excluded"].items())) or "0"
                cells = [fmt_cell(c[0], agg) for c in COLUMNS]
                lines.append("| " + " | ".join([m] + cells + [f"{agg['n_success']}/{agg['n_valid']}", excl]) + " |")
            lines.append("")
    if fmt != "latex":
        lines.append("Values: mean ± std over successful transitions; TSR: % with 95% Wilson interval.")
    return "\n".join(lines)


def write_csv(results: dict, path: Path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "direction", "n_valid", "n_success", "TSR", "TSR_lo", "TSR_hi"]
                   + [f"{k}_{s}" for k in ("MJA", "RJJ", "MAR", "MPJPE") for s in ("mean", "std", "n")])  # fmt: skip
        for (m, direction), agg in results.items():
            row = [m, direction, agg["n_valid"], agg["n_success"], *agg["TSR"]]
            for k in ("MJA", "RJJ", "MAR", "MPJPE"):
                row += list(agg[k])
            w.writerow(row)


def write_per_transition(transitions: list[Transition], path: Path):
    with open(path, "w", newline="") as f:
        keys = [k for k in asdict(transitions[0]) if k != "extra"] + ["window_s", "max_tilt_rad"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for t in transitions:
            row = asdict(t)
            row.update(row.pop("extra"))
            w.writerow(row)


# ============================================================================ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="log folders, or parents searched recursively")
    p.add_argument("--t-post", type=float, default=1.0, help="seconds after handover in the window (default 1.0)")
    p.add_argument("--t-track", type=float, default=2.0, help="seconds after handover for MPJPE (default 2.0)")
    p.add_argument("--fall-tilt", type=float, default=1.0, help="base tilt (rad) counted as a fall (default 1.0)")
    p.add_argument("--include-root", action="store_true", help="include the root body in MPJPE")
    p.add_argument("--methods", nargs="+", help="methods to show, in order (default: all found)")
    p.add_argument("--format", choices=["md", "latex", "csv"], default="md")
    p.add_argument("--out", type=Path, help="write the table here instead of stdout (required for csv)")
    p.add_argument("--per-transition", type=Path, help="also write one CSV row per transition")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    trial_dirs = find_trials(args.paths)
    if not trial_dirs:
        sys.exit(f"No transition logs (meta.json) found under {[str(p) for p in args.paths]}")

    transitions: list[Transition] = []
    for path in trial_dirs:
        trial = load_trial(path)
        body_idx = list(range(0 if args.include_root else 1, len(trial.meta["body_names"])))
        transitions += extract_transitions(trial, args.t_post, args.t_track, args.fall_tilt, body_idx)
    if not transitions:
        sys.exit("Logs found, but they contain no policy handovers.")

    found = sorted({t.method for t in transitions}, key=lambda m: (DEFAULT_ORDER.index(m) if m in DEFAULT_ORDER
                                                                   else len(DEFAULT_ORDER), m))  # fmt: skip
    methods = args.methods or found
    directions = ["loco->mimic", "mimic->loco"]
    results = {}
    for m in methods:
        for direction in directions:
            subset = [t for t in transitions if t.method == m and t.direction == direction]
            if subset:
                results[(m, direction)] = aggregate(subset)

    n_valid = sum(t.status == "valid" for t in transitions)
    print(f"{len(trial_dirs)} log(s), {len(transitions)} handovers, {n_valid} valid "
          f"(window: command -> handover + {args.t_post}s; MPJPE over {args.t_track}s)", file=sys.stderr)  # fmt: skip

    if args.format == "csv":
        if not args.out:
            sys.exit("--format csv needs --out")
        write_csv(results, args.out)
    else:
        text = render(results, methods, directions, args.format)
        if args.out:
            args.out.write_text(text + "\n")
        else:
            print(text)
    if args.out:
        print(f"table -> {args.out}", file=sys.stderr)
    if args.per_transition:
        write_per_transition(transitions, args.per_transition)
        print(f"per-transition rows -> {args.per_transition}", file=sys.stderr)


if __name__ == "__main__":
    main()
