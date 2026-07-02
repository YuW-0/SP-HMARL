# SP-HMARL

Research codebase for hierarchical multi-agent reinforcement learning (HMARL) applied to secure participant selection in distributed PKI / certificate governance settings.

## Repository layout

| Directory | Description |
|-----------|-------------|
| [`src/`](src/) | Main DQN / scheduler training and evaluation scripts |
| [`baseline_methods/`](baseline_methods/) | Baseline strategies, experiments, and plotting utilities |
| [`cost_analysis/`](cost_analysis/) | On-chain (Solidity, geth gas) and off-chain timing cost analysis |
| [`Malicious behavior experiment/`](Malicious%20behavior%20experiment/) | Malicious-node behavior experiments |
| [`models/`](models/) | Unified selector and scheduler checkpoints (see [`models/README.md`](models/README.md)) |
| [`environment_exports/`](environment_exports/) | Conda / pip environment lock files |

## Prerequisites

- Python 3.11+
- PyTorch (see [`environment_exports/conda_environment_minimal.yml`](environment_exports/conda_environment_minimal.yml))
- Node.js 18+ for on-chain scripts under [`cost_analysis/`](cost_analysis/)

## Setup

### Python environment

```bash
conda env create -f environment_exports/conda_environment_minimal.yml
conda activate base
pip install -r environment_exports/requirements_freeze.txt
```

Adjust the environment name and activation command to match your local conda setup.

### Node dependencies (on-chain / off-chain sim)

```bash
cd cost_analysis
npm install
cp .env.example .env
```

Edit `cost_analysis/.env` with your **local dev-network** private keys. Keys in `.env.example` are for Ganache / Hardhat-style local testing only. **Never use them on mainnet or public testnets.**

## Model checkpoints

Training scripts expect PyTorch checkpoints such as:

- `models/selector_full/policy_net_state_dict.pth` — primary selector network
- `models/selector_normal/policy_net_state_dict.pth` — normal-scenario variant
- `models/scheduler_full/scheduler_policy_net_state_dict.pth` — scheduler policy

Path constants and legacy aliases are defined in [`model_paths.py`](model_paths.py). These weight files are **not included** in the repository. Train them with scripts under [`src/`](src/) and [`baseline_methods/`](baseline_methods/), or place compatible checkpoints in the paths above before running evaluation.

## Quick start

### Train selector (DDQN)

```bash
python src/train_selector_full.py
python src/train_selector_ablation_no_slidewindow.py
python src/train_selector_ablation_no_hunger.py
```

### Train / evaluate scheduler

```bash
python src/train_scheduler_agent.py --help
python src/evaluate_scheduler_agent.py --help
```

### Run baseline experiments

```bash
python baseline_methods/main.py --help
```

### Off-chain commit-reveal simulation

```bash
cd cost_analysis
node onchain_cost/offchain_sim/commit_reveal_sim.js
```

### geth gas measurement

```bash
cd cost_analysis
GAS_RUNS=20 node onchain_cost/geth_gas/measure_governance_gas.js
```

See [`cost_analysis/onchain_cost/geth_gas/README.md`](cost_analysis/onchain_cost/geth_gas/README.md) for details.

## Security notes

- Hardcoded contract addresses in Solidity files are for **local / research deployments** only.
- Keep real private keys in `cost_analysis/.env` (git-ignored). Do not commit `.env`.
- If any key in `.env.example` was ever used on a live network, rotate it before publishing.

## License

Solidity contracts are licensed under GPL-3.0 (see SPDX headers). Other project files are distributed under GPL-3.0 unless noted otherwise. See [LICENSE](LICENSE).
