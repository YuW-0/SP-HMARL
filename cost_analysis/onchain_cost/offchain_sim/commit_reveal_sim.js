/**
 * commit_reveal_sim.js
 *
 * Off-chain simulation without a blockchain or RPC:
 *   - Computes commitment from the seven-field abi.encodePacked layout.
 *   - Simulates the two transactions, commit -> reveal.
 *   - Verifies the EIP-712 CommitIntent signature against the same domain and struct hash used by the contract.
 *
 * Dependency: ethers v6 (npm i ethers)
 * Run: node offchain_sim/commit_reveal_sim.js
 */

const { ethers } = require("ethers");
const { readSinglePrivateKey } = require("../../env_utils");

// ======================== Constants aligned with contract literals ========================

const EIP712_DOMAIN = {
  name: "TDSNA_CertificateRef",
  version: "1",
  // chainId and verifyingContract are injected from the mock environment.
};

const COMMIT_INTENT_TYPES = {
  CommitIntent: [
    { name: "commitment", type: "bytes32" },
    { name: "nonce", type: "uint256" },
    { name: "expiry", type: "uint256" },
  ],
};

// ======================== Mock data ========================

const MOCK = {
  privateKey: readSinglePrivateKey("MOCK_SIGNER_PRIVATE_KEY", "mock signer private key"),
  contractAddress: "0x5FbDB2315678afecb367f032d93F642f64180aa3",
  chainId: 31337,
  contentHash: ethers.keccak256(ethers.toUtf8Bytes("ipfs-certificate-file-bytes-demo")),
  kind: 1n,
  dataSize: 1024n,
  amountWei: ethers.parseEther("0.01"),
  salt: 123456789n,
  revealDeadlineBlock: 9999n,
  extension: '{"desc":"demo data sharing request"}',
};

// ======================== Core helpers ========================

/**
 * Compute commitment with the same field order as Solidity abi.encodePacked:
 * address, bytes32, uint256, uint256, uint256, uint256, uint256.
 */
function computeCommitment(requestor, contentHash, kind, dataSize, amountWei, salt, revealDeadlineBlock) {
  return ethers.solidityPackedKeccak256(
    ["address", "bytes32", "uint256", "uint256", "uint256", "uint256", "uint256"],
    [requestor, contentHash, kind, dataSize, amountWei, salt, revealDeadlineBlock]
  );
}

/**
 * Build the domain and message required for EIP-712 signing.
 */
function buildTypedData(commitment, nonce, expiry) {
  const domain = {
    ...EIP712_DOMAIN,
    chainId: MOCK.chainId,
    verifyingContract: MOCK.contractAddress,
  };
  const message = { commitment, nonce, expiry };
  return { domain, types: COMMIT_INTENT_TYPES, message };
}

// ======================== In-memory chain state ========================

class MockChainState {
  constructor() {
    this.blockNumber = 100;
    this.commits = {};            // address -> CommitSlot
    this.userNonces = {};         // address -> uint256
    this.contentOwner = {};       // bytes32 -> address
    this.requests = [];           // DataSharingRequest[]
    this.revealedRequest = {};    // serial -> bool
    this.handled = {};            // serial -> bool
    this.balance = 0n;
  }

  getNonce(addr) {
    return BigInt(this.userNonces[addr] || 0);
  }
}

// ======================== Mock transactions ========================

function mockTxCommit(state, sender, commitment, revealDeadlineBlock, depositWei) {
  if (commitment === ethers.ZeroHash) throw new Error("empty commitment");
  if (revealDeadlineBlock <= BigInt(state.blockNumber)) throw new Error("deadline must be future block");
  if (depositWei <= 0n) throw new Error("deposit required");
  if (state.commits[sender] && state.commits[sender].active) throw new Error("existing active commit");

  state.commits[sender] = {
    commitment,
    revealDeadlineBlock,
    depositWei,
    active: true,
  };
  state.balance += depositWei;

  console.log(`[TX1 commit] sender=${sender}`);
  console.log(`  commitment = ${commitment}`);
  console.log(`  deadline   = block #${revealDeadlineBlock}`);
  console.log(`  deposit    = ${ethers.formatEther(depositWei)} ETH`);
  return true;
}

function mockTxReveal(state, sender, contentHash, kind, dataSize, amountWei, salt, revealDeadlineBlock, extension, sig) {
  const slot = state.commits[sender];
  if (!slot || !slot.active) throw new Error("no active commit");
  if (BigInt(state.blockNumber) > slot.revealDeadlineBlock) throw new Error("commit expired");

  const recomputed = computeCommitment(sender, contentHash, kind, dataSize, amountWei, salt, revealDeadlineBlock);
  if (recomputed !== slot.commitment) throw new Error("commitment mismatch");
  if (amountWei !== slot.depositWei) throw new Error("amount != deposit");
  if (revealDeadlineBlock !== slot.revealDeadlineBlock) throw new Error("deadline mismatch");

  const { domain, types, message } = buildTypedData(recomputed, state.getNonce(sender), revealDeadlineBlock);
  const recovered = ethers.verifyTypedData(domain, types, message, sig);
  if (recovered.toLowerCase() !== sender.toLowerCase()) {
    throw new Error(`invalid EIP-712 signature: recovered=${recovered}, expected=${sender}`);
  }

  const existing = state.contentOwner[contentHash];
  if (existing && existing.toLowerCase() !== sender.toLowerCase()) {
    throw new Error("contentHash owned by another");
  }
  state.contentOwner[contentHash] = sender;

  slot.active = false;
  slot.commitment = ethers.ZeroHash;
  slot.depositWei = 0n;

  state.userNonces[sender] = (state.userNonces[sender] || 0n) + 1n;

  const serial = state.requests.length;
  state.requests.push({
    serialNumber: serial,
    requestor: sender,
    kind,
    dataSize,
    amount: amountWei,
    extension,
  });
  state.handled[serial] = false;
  state.revealedRequest[serial] = true;

  console.log(`[TX2 reveal] sender=${sender}`);
  console.log(`  contentHash= ${contentHash}`);
  console.log(`  serial     = ${serial}`);
  console.log(`  kind       = ${kind}`);
  console.log(`  amount     = ${ethers.formatEther(amountWei)} ETH`);
  console.log(`  EIP-712 OK : recovered signer matches sender`);
  return serial;
}

function mockGetUnhandledRequests(state) {
  for (let i = 0; i < state.requests.length; i++) {
    if (!state.handled[i] && state.revealedRequest[i]) {
      return { found: true, serial: i };
    }
  }
  return { found: false, serial: 0 };
}

// ======================== Main flow ========================

async function main() {
  const wallet = new ethers.Wallet(MOCK.privateKey);
  const sender = wallet.address;
  console.log("=== Commit-Reveal Simulation ===\n");
  console.log("Requestor :", sender);
  console.log("ContentHash:", MOCK.contentHash);
  console.log("Chain ID   :", MOCK.chainId);
  console.log("Contract   :", MOCK.contractAddress);
  console.log();

  const state = new MockChainState();

  const commitment = computeCommitment(
    sender, MOCK.contentHash, MOCK.kind, MOCK.dataSize,
    MOCK.amountWei, MOCK.salt, MOCK.revealDeadlineBlock
  );
  console.log("Computed commitment:", commitment, "\n");

  mockTxCommit(state, sender, commitment, MOCK.revealDeadlineBlock, MOCK.amountWei);
  console.log();

  const { domain, types, message } = buildTypedData(
    commitment, state.getNonce(sender), MOCK.revealDeadlineBlock
  );
  const sig = await wallet.signTypedData(domain, types, message);
  console.log("[EIP-712 sign] CommitIntent signed offline");
  console.log("  signature  =", sig, "\n");

  const serial = mockTxReveal(
    state, sender, MOCK.contentHash, MOCK.kind, MOCK.dataSize,
    MOCK.amountWei, MOCK.salt, MOCK.revealDeadlineBlock,
    MOCK.extension, sig
  );
  console.log();

  const unhandled = mockGetUnhandledRequests(state);
  console.log("[NA getUnhandledRequests]", unhandled.found ? `serial=${unhandled.serial}` : "none");
  console.log("  Request:", JSON.stringify(state.requests[unhandled.serial], (_, v) =>
    typeof v === "bigint" ? v.toString() : v, 2));
  console.log();

  console.log("=== Error case: wrong salt ===");
  state.commits[sender] = { commitment, revealDeadlineBlock: MOCK.revealDeadlineBlock, depositWei: MOCK.amountWei, active: true };
  try {
    mockTxReveal(
      state, sender, MOCK.contentHash, MOCK.kind, MOCK.dataSize,
      MOCK.amountWei, 999n, MOCK.revealDeadlineBlock,
      MOCK.extension, sig
    );
  } catch (e) {
    console.log("  Expected error:", e.message);
  }

  console.log("\n=== Simulation complete ===");
}

main().catch(console.error);