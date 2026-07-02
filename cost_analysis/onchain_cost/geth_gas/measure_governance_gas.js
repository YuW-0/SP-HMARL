const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const solc = require("solc");
const { ethers } = require("ethers");
const { readPrivateKeysFromEnv } = require("../../env_utils");

const ROOT = path.resolve(__dirname);
const REPO_ROOT = path.resolve(ROOT, "../../..");
const GETH = process.env.GETH_BIN || path.join(REPO_ROOT, ".local/geth/geth");
const RPC_URL = process.env.GETH_RPC_URL || "http://127.0.0.1:8545";
const RUNS = Number(process.env.GAS_RUNS || 20);
const WRITE_RESULTS = process.env.GAS_WRITE_RESULTS !== "0";
const RESULTS_DIR = path.join(ROOT, "results");

const PRIVATE_KEYS = readPrivateKeysFromEnv({
  commaSeparatedVar: "GETH_DEV_PRIVATE_KEYS",
  expectedCount: 5,
  label: "geth dev private keys",
});

const NA_PKS = Array.from({ length: 12 }, (_, i) => `pk-na-${i + 1}`);

function compileContract(sourcePath, contractName) {
  const source = fs.readFileSync(sourcePath, "utf8");
  const input = {
    language: "Solidity",
    sources: {
      [path.basename(sourcePath)]: { content: source }
    },
    settings: {
      viaIR: true,
      optimizer: { enabled: true, runs: 200 },
      outputSelection: {
        "*": {
          "*": ["abi", "evm.bytecode.object"]
        }
      }
    }
  };
  const output = JSON.parse(solc.compile(JSON.stringify(input)));
  if (output.errors) {
    const fatal = output.errors.filter((e) => e.severity === "error");
    if (fatal.length > 0) {
      throw new Error(fatal.map((e) => e.formattedMessage).join("\n"));
    }
  }
  const compiled = output.contracts[path.basename(sourcePath)][contractName];
  return {
    abi: compiled.abi,
    bytecode: `0x${compiled.evm.bytecode.object}`
  };
}

async function waitRpc(provider, attempts = 80) {
  for (let i = 0; i < attempts; i++) {
    try {
      await provider.send("eth_chainId", []);
      return;
    } catch (_err) {
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }
  throw new Error(`geth RPC not reachable at ${RPC_URL}`);
}

async function startGethIfNeeded() {
  const provider = new ethers.JsonRpcProvider(RPC_URL);
  try {
    await provider.send("eth_chainId", []);
    return { provider, process: null, external: true };
  } catch (_err) {
    // Start a local geth dev chain below.
  }

  const datadir = path.join(ROOT, `.geth-dev-${Date.now()}`);
  const rpc = new URL(RPC_URL);
  fs.mkdirSync(datadir, { recursive: true });
  const args = [
    "--dev",
    "--datadir", datadir,
    "--ipcdisable",
    "--http",
    "--http.addr", rpc.hostname,
    "--http.port", rpc.port || "8545",
    "--http.api", "eth,net,web3,debug",
    "--http.vhosts", "*",
    "--dev.period", "0",
    "--verbosity", "2"
  ];
  const child = spawn(GETH, args, {
    cwd: ROOT,
    stdio: ["ignore", "pipe", "pipe"]
  });
  child.stdout.on("data", (data) => process.stdout.write(`[geth] ${data}`));
  child.stderr.on("data", (data) => process.stderr.write(`[geth] ${data}`));
  child.on("exit", (code) => {
    if (code !== 0 && code !== null) {
      console.error(`[geth] exited with code ${code}`);
    }
  });

  await waitRpc(provider);
  return { provider, process: child, external: false };
}

async function fundWallets(provider, wallets) {
  const accounts = await provider.send("eth_accounts", []);
  if (!accounts.length) {
    throw new Error("geth dev account is unavailable");
  }
  const devSigner = await provider.getSigner(accounts[0]);
  for (const wallet of wallets) {
    const balance = await provider.getBalance(wallet.address);
    if (balance < ethers.parseEther("10")) {
      const tx = await devSigner.sendTransaction({
        to: wallet.address,
        value: ethers.parseEther("100")
      });
      await tx.wait();
    }
  }
  return devSigner;
}

async function deploy(compiled, signer, args = []) {
  const factory = new ethers.ContractFactory(compiled.abi, compiled.bytecode, signer);
  const contract = await factory.deploy(...args);
  await contract.waitForDeployment();
  return contract;
}

async function mineBlocks(signer, count) {
  const address = await signer.getAddress();
  for (let i = 0; i < count; i++) {
    const tx = await signer.sendTransaction({ to: address, value: 0 });
    await tx.wait();
  }
}

function splitSig(signature) {
  const parsed = ethers.Signature.from(signature);
  return { v: parsed.v, r: parsed.r, s: parsed.s };
}

async function expectRevert(action, message) {
  try {
    await action();
  } catch (_err) {
    return;
  }
  throw new Error(message);
}

async function makeCommitment(provider, contract, actor, i, deadlineOffset = 30n) {
  const currentBlock = BigInt(await provider.send("eth_blockNumber", []));
  const revealDeadlineBlock = currentBlock + deadlineOffset;
  const contentHash = ethers.keccak256(ethers.toUtf8Bytes(`certificate-content-${i}-${Date.now()}`));
  const kind = 1n;
  const dataSize = 1024n + BigInt(i);
  const amountWei = ethers.parseEther("0.01");
  const salt = BigInt(100000 + i);
  const commitment = ethers.solidityPackedKeccak256(
    ["address", "bytes32", "uint256", "uint256", "uint256", "uint256", "uint256"],
    [actor.address, contentHash, kind, dataSize, amountWei, salt, revealDeadlineBlock]
  );
  const nonce = await contract.userNonces(actor.address);
  const network = await provider.getNetwork();
  const domain = {
    name: "TDSNA_CertificateRef",
    version: "1",
    chainId: network.chainId,
    verifyingContract: await contract.getAddress()
  };
  const types = {
    CommitIntent: [
      { name: "commitment", type: "bytes32" },
      { name: "nonce", type: "uint256" },
      { name: "expiry", type: "uint256" }
    ]
  };
  const signature = await actor.wallet.signTypedData(domain, types, {
    commitment,
    nonce,
    expiry: revealDeadlineBlock
  });
  return {
    contentHash,
    kind,
    dataSize,
    amountWei,
    salt,
    revealDeadlineBlock,
    commitment,
    signature
  };
}

async function prepareRotation(contract, naActors) {
  const threshold = 5n;
  const maxTerm = await contract.maxTerm();
  const target = (maxTerm - 1n) * threshold;
  await (await contract.connect(naActors[0].signer).incCurrentTermCount(target)).wait();
  const result = naActors.map((a) => a.address).join(",");
  for (let i = 0; i < 4; i++) {
    await (await contract.connect(naActors[i].signer).submitTermResult(result)).wait();
  }
}

function summarize(values) {
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  return {
    samples: n,
    mean: Math.round(mean),
    std: Math.round(Math.sqrt(variance)),
    min: Math.min(...values),
    max: Math.max(...values)
  };
}

function toCsv(summaryRows) {
  const header = "operation,contract,function,samples,mean_gas,std_gas,min_gas,max_gas";
  const rows = summaryRows.map((row) => [
    row.operation,
    row.contract,
    row.function,
    row.samples,
    row.mean,
    row.std,
    row.min,
    row.max
  ].join(","));
  return `${header}\n${rows.join("\n")}\n`;
}

async function main() {
  fs.mkdirSync(RESULTS_DIR, { recursive: true });

  const certCompiled = compileContract(
    path.join(ROOT, "contracts/CertificateGovernanceGas.sol"),
    "TDSNA_CertificateRefGas"
  );
  const rotationCompiled = compileContract(
    path.join(ROOT, "contracts/CARotationGas.sol"),
    "NARotationGas"
  );

  const gethContext = await startGethIfNeeded();
  const provider = gethContext.provider;
  await waitRpc(provider);

  const wallets = PRIVATE_KEYS.map((pk) => new ethers.Wallet(pk, provider));
  while (wallets.length < 12) {
    wallets.push(ethers.Wallet.createRandom().connect(provider));
  }
  const actors = wallets.map((wallet) => ({
    wallet,
    signer: new ethers.NonceManager(wallet),
    address: wallet.address
  }));
  const user = actors[0];
  const sweeper = actors[1];
  const treasury = actors[2];
  const naActors = actors.slice(0, 5);
  const devSigner = new ethers.NonceManager(await fundWallets(provider, wallets));

  const versionOutput = await new Promise((resolve) => {
    const child = spawn(GETH, ["version"]);
    let out = "";
    child.stdout.on("data", (data) => { out += data.toString(); });
    child.on("close", () => resolve(out.trim()));
  });

  const samples = {
    commit: [],
    reveal: [],
    sweep: [],
    rotation: [],
    emergencyRequest: [],
    emergencyActivation: [],
    consistencyMarking: [],
    consistencyMarking_k3: [],
    consistencyMarking_k5: [],
    consistencyMarking_k7: [],
    consistencyMarking_k9: []
  };

  try {
    for (let i = 0; i < RUNS; i++) {
      const cert = await deploy(certCompiled, devSigner, [treasury.address]);
      const req = await makeCommitment(provider, cert, user, i);
      const commitTx = await cert.connect(user.signer).commit(req.commitment, req.revealDeadlineBlock, {
        value: req.amountWei
      });
      const commitReceipt = await commitTx.wait();
      samples.commit.push(Number(commitReceipt.gasUsed));

      const sig = splitSig(req.signature);
      if (i === 0) {
        await expectRevert(
          () => cert.connect(user.signer).reveal.staticCall(
            req.contentHash,
            req.kind,
            req.dataSize,
            req.amountWei,
            req.salt,
            req.revealDeadlineBlock,
            `extension-${i}`,
            sig.v,
            sig.r,
            sig.s
          ),
          "same-block reveal was not rejected"
        );
      }
      const revealTx = await cert.connect(user.signer).reveal(
        req.contentHash,
        req.kind,
        req.dataSize,
        req.amountWei,
        req.salt,
        req.revealDeadlineBlock,
        `extension-${i}`,
        sig.v,
        sig.r,
        sig.s,
        { gasLimit: 1000000 }
      );
      const revealReceipt = await revealTx.wait();
      samples.reveal.push(Number(revealReceipt.gasUsed));

      const sweepCert = await deploy(certCompiled, devSigner, [treasury.address]);
      const sweepReq = await makeCommitment(provider, sweepCert, sweeper, i + 1000, 3n);
      await (await sweepCert.connect(sweeper.signer).commit(sweepReq.commitment, sweepReq.revealDeadlineBlock, {
        value: sweepReq.amountWei
      })).wait();
      await mineBlocks(devSigner, 4);
      const sweepTx = await sweepCert.connect(user.signer).sweepExpiredCommit(sweeper.address);
      const sweepReceipt = await sweepTx.wait();
      samples.sweep.push(Number(sweepReceipt.gasUsed));

      const rotation = await deploy(rotationCompiled, devSigner, [
        naActors.map((a) => a.address),
        NA_PKS.slice(0, 5)
      ]);
      await prepareRotation(rotation, naActors);
      const updateTx = await rotation.connect(naActors[0].signer).updateNAsAndTerm(
        naActors.map((a) => a.address),
        NA_PKS.slice(0, 5),
        10
      );
      const updateReceipt = await updateTx.wait();
      samples.rotation.push(Number(updateReceipt.gasUsed));

      const emergencyOrdinary = await deploy(rotationCompiled, devSigner, [
        naActors.map((a) => a.address),
        NA_PKS.slice(0, 5)
      ]);
      const ordinaryTx = await emergencyOrdinary.connect(naActors[0].signer).requestEmergencyRotation();
      const ordinaryReceipt = await ordinaryTx.wait();
      samples.emergencyRequest.push(Number(ordinaryReceipt.gasUsed));

      const emergencyTrigger = await deploy(rotationCompiled, devSigner, [
        naActors.map((a) => a.address),
        NA_PKS.slice(0, 5)
      ]);
      for (let j = 0; j < 3; j++) {
        await (await emergencyTrigger.connect(naActors[j].signer).requestEmergencyRotation()).wait();
      }
      const activationTx = await emergencyTrigger.connect(naActors[3].signer).requestEmergencyRotation();
      const activationReceipt = await activationTx.wait();
      samples.emergencyActivation.push(Number(activationReceipt.gasUsed));

      const voting = await deploy(rotationCompiled, devSigner, [
        naActors.map((a) => a.address),
        NA_PKS.slice(0, 5)
      ]);
      await prepareRotation(voting, naActors);
      const candidates = Array.from({ length: 5 }, () => ethers.Wallet.createRandom().address);
      for (const address of candidates) {
        await (await voting.connect(naActors[0].signer).registerNA(
          address,
          `pk-${address}`
        )).wait();
      }
      for (let j = 0; j < 3; j++) {
        await (await voting.connect(naActors[j].signer).submitVote(candidates, [0, -20, 50, 50, 10])).wait();
      }
      if (!(await voting.votingPhase()) || (await voting.finalized())) {
        throw new Error("three votes unexpectedly finalized rotation");
      }
      await expectRevert(
        () => voting.connect(naActors[0].signer).submitVote.staticCall(
          candidates,
          [0, -20, 50, 50, 10]
        ),
        "duplicate vote was accepted"
      );
      const invalidCandidates = candidates.slice();
      invalidCandidates[4] = ethers.Wallet.createRandom().address;
      await expectRevert(
        () => voting.connect(naActors[3].signer).submitVote.staticCall(
          invalidCandidates,
          [0, -20, 50, 50, 10]
        ),
        "unregistered candidate was accepted"
      );
      await expectRevert(
        () => voting.connect(naActors[3].signer).submitVote.staticCall(
          candidates.slice(0, 4),
          [0, -20, 50, 50]
        ),
        "short candidate list was accepted"
      );
      const duplicateCandidates = candidates.slice();
      duplicateCandidates[4] = duplicateCandidates[0];
      await expectRevert(
        () => voting.connect(naActors[3].signer).submitVote.staticCall(
          duplicateCandidates,
          [0, -20, 50, 50, 10]
        ),
        "duplicate candidate was accepted"
      );

      const finalVoteTx = await voting.connect(naActors[3].signer).submitVote(candidates, [100, -20, 50, 50, 10]);
      const finalVoteReceipt = await finalVoteTx.wait();
      const lowRep = await voting.lowReputationCAs(naActors[3].address);
      if (!lowRep) {
        throw new Error("consistency filtering did not mark the deviating voter");
      }
      const violationEvents = finalVoteReceipt.logs
        .map((log) => {
          try {
            return voting.interface.parseLog(log);
          } catch (_err) {
            return null;
          }
        })
        .filter((event) => event && event.name === "VoteViolation");
      if (violationEvents.length !== 1) {
        throw new Error(`deviating voter was penalized ${violationEvents.length} times`);
      }
      const finalizedEvents = finalVoteReceipt.logs
        .map((log) => {
          try {
            return voting.interface.parseLog(log);
          } catch (_err) {
            return null;
          }
        })
        .filter((event) => event && event.name === "VotingFinalized");
      if (finalizedEvents.length !== 1 ||
          finalizedEvents[0].args.voterCount !== 4n ||
          finalizedEvents[0].args.quorum !== 4n) {
        throw new Error("4-of-5 finalization event mismatch");
      }

      const expectedOrder = [
        candidates[2],
        candidates[3],
      ].sort((a, b) => BigInt(a) < BigInt(b) ? -1 : 1).concat([
        candidates[4],
        candidates[0],
        candidates[1],
      ]);
      const actualOrder = [];
      for (let j = 0; j < 5; j++) {
        actualOrder.push(await voting.NAs(j));
      }
      if (actualOrder.map((v) => v.toLowerCase()).join(",") !==
          expectedOrder.map((v) => v.toLowerCase()).join(",")) {
        throw new Error(`median-Q ordering mismatch: ${actualOrder.join(",")}`);
      }
      if (!(await voting.votingPhase()) || (await voting.finalized())) {
        throw new Error("voting state was not reset for the next term");
      }
      samples.consistencyMarking.push(Number(finalVoteReceipt.gasUsed));

      if (i === 0) {
        const insufficient = await deploy(rotationCompiled, devSigner, [
          naActors.map((a) => a.address),
          NA_PKS.slice(0, 5)
        ]);
        await prepareRotation(insufficient, naActors);
        const baseCandidates = naActors.map((a) => a.address);
        const alternateAddresses = Array.from({ length: 4 }, () => ethers.Wallet.createRandom().address);
        for (const address of alternateAddresses) {
          await (await insufficient.connect(naActors[0].signer).registerNA(
            address,
            `pk-${address}`
          )).wait();
        }
        const sparseCandidateLists = [
          [baseCandidates[0], baseCandidates[1], baseCandidates[2], baseCandidates[3], alternateAddresses[0]],
          [baseCandidates[0], baseCandidates[1], baseCandidates[2], baseCandidates[3], alternateAddresses[1]],
          [baseCandidates[0], baseCandidates[1], baseCandidates[2], baseCandidates[3], alternateAddresses[2]],
          [baseCandidates[0], baseCandidates[1], baseCandidates[2], baseCandidates[3], alternateAddresses[3]]
        ];
        for (let j = 0; j < 3; j++) {
          await (await insufficient.connect(naActors[j].signer).submitVote(
            sparseCandidateLists[j],
            [50, 40, 30, 20, 10]
          )).wait();
        }
        await expectRevert(
          () => insufficient.connect(naActors[3].signer).submitVote.staticCall(
            sparseCandidateLists[3],
            [50, 40, 30, 20, 10]
          ),
          "rotation accepted fewer than five majority-supported candidates"
        );
      }

      // Dynamic k scalability tests
      for (const k of [3, 5, 7, 9]) {
        console.log(`  k=${k}: Deploying contract...`);
        const naActors_k = actors.slice(0, k);
        const NA_PKS_k = NA_PKS.slice(0, k);
        const voting_k = await deploy(rotationCompiled, devSigner, [
          naActors_k.map((a) => a.address),
          NA_PKS_k
        ]);
        
        console.log(`  k=${k}: incCurrentTermCount...`);
        // Prepare rotation for k NAs
        const threshold = BigInt(k);
        const maxTerm = await voting_k.maxTerm();
        const target = (maxTerm - 1n) * threshold;
        await (await voting_k.connect(naActors_k[0].signer).incCurrentTermCount(target)).wait();
        const result = naActors_k.map((a) => a.address).join(",");
        
        console.log(`  k=${k}: submitting term results...`);
        const quorum_k = Math.floor((k * 2) / 3) + 1;
        for (let j = 0; j < quorum_k; j++) {
          await (await voting_k.connect(naActors_k[j].signer).submitTermResult(result)).wait();
        }
        
        console.log(`  k=${k}: registering candidates...`);
        // Register candidates
        const candidates = Array.from({ length: k }, () => ethers.Wallet.createRandom().address);
        for (const address of candidates) {
          await (await voting_k.connect(naActors_k[0].signer).registerNA(
            address,
            `pk-${address}`
          )).wait();
        }
        
        console.log(`  k=${k}: submitting initial votes...`);
        // Submit quorum_k - 1 votes
        const standard_qValues = Array.from({ length: k }, (_, idx) => idx === 0 ? 0 : 50);
        for (let j = 0; j < quorum_k - 1; j++) {
          await (await voting_k.connect(naActors_k[j].signer).submitVote(candidates, standard_qValues)).wait();
        }
        
        console.log(`  k=${k}: submitting final vote...`);
        // Final vote triggers finalization
        const final_qValues = standard_qValues.slice();
        final_qValues[0] = 100; // deviate to trigger marking / consistency filtering
        
        const finalVoteTx = await voting_k.connect(naActors_k[quorum_k - 1].signer).submitVote(candidates, final_qValues);
        const finalVoteReceipt = await finalVoteTx.wait();
        
        console.log(`  k=${k}: success! Gas used: ${finalVoteReceipt.gasUsed}`);
        samples[`consistencyMarking_k${k}`].push(Number(finalVoteReceipt.gasUsed));
      }

      console.log(`completed gas run ${i + 1}/${RUNS}`);
    }

    const summaryRows = [
      { operation: "Commit request", contract: "CertificateGovernance", function: "commit()", key: "commit" },
      { operation: "Reveal request", contract: "CertificateGovernance", function: "reveal()", key: "reveal" },
      { operation: "Expired commit sweep", contract: "CertificateGovernance", function: "sweepExpiredCommit()", key: "sweep" },
      { operation: "Normal CA rotation", contract: "CARotation", function: "updateNAsAndTerm()", key: "rotation" },
      { operation: "Emergency request", contract: "CARotation", function: "requestEmergencyRotation()", key: "emergencyRequest" },
      { operation: "Emergency activation", contract: "CARotation", function: "threshold requestEmergencyRotation()", key: "emergencyActivation" },
      { operation: "Consistency filtering / marking", contract: "CARotation", function: "quorum submitVote()", key: "consistencyMarking" },
      { operation: "Consistency filtering / marking (k=3)", contract: "CARotation", function: "quorum submitVote()", key: "consistencyMarking_k3" },
      { operation: "Consistency filtering / marking (k=5)", contract: "CARotation", function: "quorum submitVote()", key: "consistencyMarking_k5" },
      { operation: "Consistency filtering / marking (k=7)", contract: "CARotation", function: "quorum submitVote()", key: "consistencyMarking_k7" },
      { operation: "Consistency filtering / marking (k=9)", contract: "CARotation", function: "quorum submitVote()", key: "consistencyMarking_k9" }
    ].map((row) => ({ ...row, ...summarize(samples[row.key]) }));

    const result = {
      environment: {
        geth: versionOutput,
        solc: solc.version(),
        rpcUrl: RPC_URL,
        runs: RUNS,
        optimizer: "enabled, runs=200",
        committeePrototype: "fixed Threshold=5; voting quorum=4; candidate support=3; median safety-Q ranking",
        commitRevealDelay: "reveal block must be later than commit block",
        measuredAt: new Date().toISOString()
      },
      rawSamples: samples,
      summary: summaryRows
    };

    if (WRITE_RESULTS) {
      fs.writeFileSync(path.join(RESULTS_DIR, "governance_gas_results.json"), JSON.stringify(result, null, 2));
      fs.writeFileSync(path.join(RESULTS_DIR, "governance_gas_summary.csv"), toCsv(summaryRows));
    }

    console.log("\n=== Gas summary ===");
    for (const row of summaryRows) {
      console.log(`${row.operation}: mean=${row.mean}, std=${row.std}, min=${row.min}, max=${row.max}`);
    }
  } finally {
    if (gethContext.process) {
      gethContext.process.kill("SIGTERM");
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
