/**
 * eip712_intent_stub.js
 *
 * Constants that are byte-for-byte aligned with the EIP-712 definition in the
 * TDSNA_CertificateRef contract.
 * Contract side: DOMAIN_TYPEHASH / COMMIT_INTENT_TYPEHASH / DOMAIN_SEPARATOR.
 * Off-chain side: this file plus ethers v6 signTypedData / verifyTypedData.
 *
 * If name, version, or field ordering changes here, update the corresponding
 * constant and immutable definitions in the Solidity contract as well.
 */

const { ethers } = require("ethers");
const { readSinglePrivateKey } = require("../../env_utils");

// ======================== EIP-712 Domain, aligned with the contract constructor ========================

const EIP712_DOMAIN_NAME = "TDSNA_CertificateRef";
const EIP712_DOMAIN_VERSION = "1";

/**
 * Build the full domain object for ethers signTypedData.
 * @param {number|bigint} chainId - Chain ID, such as 31337, 1, or 11155111.
 * @param {string} contractAddr - Deployed contract address.
 */
function makeDomain(chainId, contractAddr) {
  return {
    name: EIP712_DOMAIN_NAME,
    version: EIP712_DOMAIN_VERSION,
    chainId: Number(chainId),
    verifyingContract: contractAddr,
  };
}

// ======================== CommitIntent type; field order participates in typehash ========================

const COMMIT_INTENT_TYPES = {
  CommitIntent: [
    { name: "commitment", type: "bytes32" },
    { name: "nonce", type: "uint256" },
    { name: "expiry", type: "uint256" },
  ],
};

// ======================== Off-chain domainSeparator / structHash helpers ========================

const DOMAIN_TYPEHASH = ethers.keccak256(
  ethers.toUtf8Bytes("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)")
);

const COMMIT_INTENT_TYPEHASH = ethers.keccak256(
  ethers.toUtf8Bytes("CommitIntent(bytes32 commitment,uint256 nonce,uint256 expiry)")
);

function computeDomainSeparator(chainId, contractAddr) {
  return ethers.keccak256(
    ethers.AbiCoder.defaultAbiCoder().encode(
      ["bytes32", "bytes32", "bytes32", "uint256", "address"],
      [
        DOMAIN_TYPEHASH,
        ethers.keccak256(ethers.toUtf8Bytes(EIP712_DOMAIN_NAME)),
        ethers.keccak256(ethers.toUtf8Bytes(EIP712_DOMAIN_VERSION)),
        chainId,
        contractAddr,
      ]
    )
  );
}

function computeStructHash(commitment, nonce, expiry) {
  return ethers.keccak256(
    ethers.AbiCoder.defaultAbiCoder().encode(
      ["bytes32", "bytes32", "uint256", "uint256"],
      [COMMIT_INTENT_TYPEHASH, commitment, nonce, expiry]
    )
  );
}

function computeDigest(domainSeparator, structHash) {
  return ethers.keccak256(
    ethers.solidityPacked(
      ["string", "bytes32", "bytes32"],
      ["\x19\x01", domainSeparator, structHash]
    )
  );
}

// ======================== Demo: print constants and a mock signature when run directly ========================

async function demo() {
  const chainId = 31337;
  const contractAddr = "0x5FbDB2315678afecb367f032d93F642f64180aa3";
  const pk = readSinglePrivateKey("MOCK_SIGNER_PRIVATE_KEY", "mock signer private key");
  const wallet = new ethers.Wallet(pk);

  console.log("=== EIP-712 Intent Stub ===\n");
  console.log("DOMAIN_TYPEHASH        :", DOMAIN_TYPEHASH);
  console.log("COMMIT_INTENT_TYPEHASH :", COMMIT_INTENT_TYPEHASH);

  const ds = computeDomainSeparator(chainId, contractAddr);
  console.log("DOMAIN_SEPARATOR       :", ds);

  const mockCommitment = ethers.keccak256(ethers.toUtf8Bytes("test-commitment"));
  const nonce = 0n;
  const expiry = 9999n;

  const sh = computeStructHash(mockCommitment, nonce, expiry);
  console.log("structHash             :", sh);

  const digest = computeDigest(ds, sh);
  console.log("digest                 :", digest);

  const domain = makeDomain(chainId, contractAddr);
  const message = { commitment: mockCommitment, nonce, expiry };
  const sig = await wallet.signTypedData(domain, COMMIT_INTENT_TYPES, message);
  console.log("signature              :", sig);

  const recovered = ethers.verifyTypedData(domain, COMMIT_INTENT_TYPES, message, sig);
  console.log("recovered signer       :", recovered);
  console.log("wallet address         :", wallet.address);
  console.log("match                  :", recovered.toLowerCase() === wallet.address.toLowerCase());
}

module.exports = {
  EIP712_DOMAIN_NAME,
  EIP712_DOMAIN_VERSION,
  COMMIT_INTENT_TYPES,
  DOMAIN_TYPEHASH,
  COMMIT_INTENT_TYPEHASH,
  makeDomain,
  computeDomainSeparator,
  computeStructHash,
  computeDigest,
};

if (require.main === module) {
  demo().catch(console.error);
}