# geth gas-cost experiment

This directory contains the geth-based gas-cost experiment for the paper's
commit-reveal request binding and on-chain governance workflow.

## Environment

- geth: install locally and set `GETH_BIN`, or place it under `<repo-root>/.local/geth/geth`
- RPC: `http://127.0.0.1:8545`
- Solidity compiler: `solc@0.8.20`
- Optimizer: enabled, 200 runs
- IR pipeline: `viaIR=true`
- Metric: transaction receipt `gasUsed`
- Secrets: copy `cost_analysis/.env.example` to `cost_analysis/.env` before running gas scripts

The script starts a local geth `--dev` network if no RPC endpoint is already
available at the configured URL. The experiment reports gas units only; it does
not estimate USD cost, block propagation latency, or mainnet confirmation time.

The measured rotation prototype uses a fixed five-member committee. A candidate
must receive at least three independent nominations. Rotation finalizes after
four valid votes, allowing one committee member to be offline. Eligible
candidates are ranked by median safety Q, support count, and address. The
commit-reveal prototype requires the reveal transaction to be mined after the
commit block.

## Run

From the `cost_analysis` directory:

```bash
cp .env.example .env
GAS_RUNS=20 node onchain_cost/geth_gas/measure_governance_gas.js
```

Set `GAS_WRITE_RESULTS=0` to run the contract assertions without replacing the
stored JSON and CSV result files.

Outputs:

- `results/governance_gas_results.json`
- `results/governance_gas_summary.csv`

## Measured operations

- `commit()`
- `reveal()`
- `sweepExpiredCommit()`
- `updateNAsAndTerm()`
- ordinary `requestEmergencyRotation()`
- threshold-triggering `requestEmergencyRotation()`
- quorum-reaching `submitVote()` that triggers consistency filtering and marking

`CARotation.sol` does not expose a standalone `markMalicious()` function.
The marking cost is therefore measured as part of the quorum-reaching `submitVote()`
transaction that triggers consistency filtering.
