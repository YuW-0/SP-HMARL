# Model checkpoints

All pretrained selector and scheduler checkpoints live under this directory. Use [`model_paths.py`](../model_paths.py) in Python code instead of hard-coding paths.

## Selector variants

Each selector subdirectory contains:

- `policy_net_state_dict.pth` — policy network weights
- `target_net_state_dict.pth` — target network weights (when saved)
- `model_info.pth` — training metadata

| Subdirectory | Description |
|--------------|-------------|
| [`selector_full/`](selector_full/) | Full temporal-manipulation (TM) selector |
| [`selector_normal/`](selector_normal/) | Normal-scenario variant (stain disabled + DSEA + Adaptive) |
| [`selector_ablation_no_slidewindow/`](selector_ablation_no_slidewindow/) | Ablation without sliding window |
| [`selector_ablation_no_hunger/`](selector_ablation_no_hunger/) | Ablation without hunger feature |
| [`selector_baseline_balance/`](selector_baseline_balance/) | Load-balancing baseline selector |

## Scheduler variants

Each scheduler subdirectory contains:

- `scheduler_policy_net_state_dict.pth` — scheduler policy weights
- `scheduler_model_info.json` — training configuration and metadata
- Training logs (`scheduler_training_log.csv`, plots) when produced by training scripts

| Subdirectory | Description |
|--------------|-------------|
| [`scheduler_full/`](scheduler_full/) | Full scheduler trained with the full TM selector |
| [`scheduler_ablation/`](scheduler_ablation/) | Ablation scheduler experiment artifacts |

## Legacy CLI aliases

Older scripts and flags may still refer to previous top-level directory names. These map to the paths above via `SELECTOR_ALIASES` and `SCHEDULER_ALIASES` in `model_paths.py`, for example:

- `models` → `selector_full`
- `models_normal` → `selector_normal`
- `models_scheduler` → `scheduler_full`
- `models_scheduler copy` → `scheduler_ablation`

Weight files (`*.pth`) are git-ignored; JSON and CSV logs under this tree may be tracked.
