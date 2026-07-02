# Off-Chain Flow Simulation (Mode A: commit -> reveal + EIP-712)

This directory contains an off-chain reference implementation and walkthrough. It does not start a blockchain and does not require RPC. Addresses, salts, extension JSON, and related values are created in the scripts under `MOCK`.

The commitment formula is byte-for-byte aligned with the seven-field `abi.encodePacked` definition in the Solidity contract.

## Dependencies

```bash
cd cost_analysis
npm install
cp .env.example .env
```

Copy `cost_analysis/.env.example` to `cost_analysis/.env` before running scripts that sign transactions or load dev accounts.

## Files

| File | Purpose |
|------|---------|
| `commit_reveal_sim.js` | Core simulation. It computes `commitment = keccak256(abi.encodePacked(...))` from the seven fields (`address, bytes32, uint256 x 5`), simulates in-memory `commit -> EIP-712 signature -> reveal`, demonstrates NA `getUnhandledRequests`, and shows a revert case caused by an incorrect salt. |
| `eip712_intent_stub.js` | EIP-712 Domain and `CommitIntent` type constants plus helper functions. It exports `makeDomain`, `computeDomainSeparator`, `computeStructHash`, and `computeDigest`. When run directly, it prints the type hash, domain separator, and a mock signature verification demo. |

## Run

```bash
# Full two-transaction simulation
node offchain_sim/commit_reveal_sim.js

# Inspect EIP-712 constants and signature verification only
node offchain_sim/eip712_intent_stub.js
```

## Solidity Alignment Notes

1. Commitment encoding: `keccak256(abi.encodePacked(address, bytes32, uint256, uint256, uint256, uint256, uint256))`. If field order or field types change, update the Solidity `reveal` function at the same time.
2. EIP-712: the contract `DOMAIN_SEPARATOR` and the off-chain `computeDomainSeparator()` must use the same `name="TDSNA_CertificateRef"`, `version="1"`, `chainId`, and `verifyingContract`.
3. `CommitIntent` type hash: the field order is `commitment(bytes32) -> nonce(uint256) -> expiry(uint256)`. If names or ordering change, update both the contract and the scripts.
4. Deposit equals service fee: `msg.value` in `commit` is treated as the fee. After a successful `reveal`, the deposit remains in the contract for `GenDSC` to distribute to NAs. If the commit expires, `sweepExpiredCommit` forfeits it to `protocolTreasury`.