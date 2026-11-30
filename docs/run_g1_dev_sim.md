# Running `g1_dev` (g1_custom_cfg) in Simulation on This Machine

`g1_dev` (registered in `robojudo/config/g1/g1_custom_cfg.py`) defaults to
`G1MujocoEnvCfg` (`env_type=MujocoEnv`, `is_sim=True`), so it runs fully in
MuJoCo simulation — no robot or Ethernet connection required. The tested setup
is this Ubuntu x86_64 laptop, conda env `robojudo` (Python 3.11), CPU-only torch.

## One-time setup (already done on this machine)

```bash
# from the repo root: /home/pradhan/Programming/RoboJoJo
conda create -n robojudo python=3.11 -y
conda activate robojudo

# CPU build of torch is enough for sim
pip install torch --index-url https://download.pytorch.org/whl/cpu

# install RoboJuDo (editable) + dependencies
pip install -e .

# install default submodules (mujoco_viewer for sim rendering)
python submodule_install.py
```

## Verify the config loads

```bash
conda activate robojudo
python -c "from robojudo.config.config_manager import ConfigManager; \
cfg = ConfigManager(config_name='g1_dev').get_cfg(); \
print(cfg.pipeline_type, cfg.env.env_type, cfg.env.is_sim)"
```

Expected output: `RlLocoMimicPipeline MujocoEnv True`

## Run the sim

```bash
conda activate robojudo
cd /home/pradhan/Programming/RoboJoJo
python scripts/run_pipeline.py -c g1_dev
```

Requires a display (this machine uses `DISPLAY=:0`) and a terminal for keyboard input.
Notes:

- A joystick/gamepad is optional; `TerminalCtrlCfg` is included in the config (terminal stdin, no Enter needed).
- In sim it holds the default pose at start — press `R` to start the motion
  (see `scripts/run_pipeline.py`).
- The MuJoCo viewer window will open; close it (or Ctrl+C the terminal) to stop.

## Controls (from `g1_dev` config)

Terminal (the `TerminalCtrl` reads keys directly from stdin — works on Wayland, no Enter needed):

| Key | Action |
|-----|--------|
| `]` | Switch to LOCO policy |
| `[` | Switch to MIMIC policy |
| `;` | Switch to next policy in `mimic_policies` |
| `'` | Switch to previous policy in `mimic_policies` |

Note: switching commands given during a T-pose transition are queued and applied as
soon as the transition finishes. Type keys into the same terminal that launched
`run_pipeline.py`. `KeyboardCtrl` (pynput, OS-global hotkeys) does not work on
Wayland sessions — use the terminal instead.

Joystick (if connected):

| Button | Action |
|--------|--------|
| `A` | LOCO policy |
| `B` | MIMIC policy |

Policies in the rotation: `Dance_wose` (BeyondMimic), `MJDance` (holosoma),
`ChaChaDance` (holosoma), plus the default `G1UnitreePolicyCfg` loco policy.
Model files live under `assets/models/g1/`.

## Troubleshooting

- `ModuleNotFoundError: mujoco` / `robojudo` → the `robojudo` conda env is not
  activated, or `pip install -e .` was not run.
- Viewer fails to open → make sure `DISPLAY` is set and `mujoco_viewer` was
  installed via `python submodule_install.py`.
- Frame-drop warnings are harmless in sim; the sim runs as fast as the configured
  `sim_dt` allows.

## Not covered here

Running on a physical G1 requires switching `env:` to `G1RealEnvCfg` (see the
commented block in `g1_custom_cfg.py`), a wired Ethernet connection to the robot
(192.168.123.x), the correct `net_if`, and the unitree SDK / `unitree_cpp`
install — see `docs/unitree_setup.md`. This laptop has no robot interface, so
sim-only for now.
