# PushT video model — lester0866/jacobian/dvxixf6d

The WAN/U-Net3D motion planner used to get **PushT-Sim 92.5% SR / 95.5% TP** (N=160).

## Files
- `model.ckpt` (38 MB) — md5 `52b1aa56e31b39a5884ec2500349a1bf`
- `run_config.yaml` (229 lines, regenerated from wandb run config)

## Wandb run
- Path: `lester0866/jacobian/dvxixf6d`
- Name: `motion_policy/pusht/u_net3d_L_128/flow/linearize_1 (2026-02-18/17-58-24)`
- State: failed (16332 steps trained, ckpt is from before failure)
- Created: 2026-02-18T22:58:37Z

## Where this is referenced
- `scripts/evaluation/pusht/evaluate_pusht.py:30` — `DEFAULT_PLANNER_RUN_ID = "dvxixf6d"`
- Companion dynamics model: `lester0866/jacobian/j1j59qzz`

## Usage (per Evan's snippet)
```python
PLANNER_CKPT = None
PLANNER_CKPT_PATH = "/path/to/pusht_run_checkpoints/lester0866/jacobian/dvxixf6d/model.ckpt"
PLANNER_CFG_PATH  = "/path/to/pusht_run_checkpoints/lester0866/jacobian/dvxixf6d/run_config.yaml"

motion_planner_cfg = PlannerCfg(
    ckpt=None,
    ckpt_path=PLANNER_CKPT_PATH,
    algorithm_config_path=PLANNER_CFG_PATH,
    diffusion_sampling_timesteps=70,
    tracker_backend="megaflow",
)
```
