const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const solc = require("solc");
const { ethers } = require("ethers");

const ROOT = path.resolve(__dirname);
const REPO_ROOT = path.resolve(ROOT, "../../..");
const GETH = process.env.GETH_BIN || path.join(REPO_ROOT, ".local/geth/geth");
const RUNS = Number(process.env.GAS_RUNS || 5);
const K_LIST = (process.env.COMMITTEE_K_LIST || "5,10,15,20")
  .split(",")
  .map((v) => Number(v.trim()))
  .filter((v) => Number.isInteger(v) && v > 0);
const DEV_GAS_LIMIT = Number(process.env.DEV_GAS_LIMIT || 120000000);
const TX_GAS_LIMIT = BigInt(process.env.TX_GAS_LIMIT || 110000000);

function timestamp() {
  const d = new Date();
  const pad = (v) => String(v).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function ensureIsolatedRoot() {
  const base = path.join(ROOT, "isolated_committee_sensitivity");
  const outRoot = path.resolve(process.env.GAS_ISOLATED_OUTPUT_ROOT || path.join(base, timestamp()));
  if (fs.existsSync(outRoot) && fs.readdirSync(outRoot).length > 0) {
    throw new Error(`Refusing to write into non-empty output root: ${outRoot}`);
  }
  for (const sub of ["results", "logs", "plots"]) {
    fs.mkdirSync(path.join(outRoot, sub), { recursive: true });
  }
  return outRoot;
}

const OUT_ROOT = ensureIsolatedRoot();
const RESULTS_DIR = path.join(OUT_ROOT, "results");
const LOGS_DIR = path.join(OUT_ROOT, "logs");
const MANIFEST_PATH = path.join(OUT_ROOT, "manifest.json");
const RUN_LOG_PATH = path.join(LOGS_DIR, "run.log");

function log(message) {
  const line = `[${new Date().toISOString()}] ${message}`;
  console.log(line);
  fs.appendFileSync(RUN_LOG_PATH, `${line}\n`);
}

function writeManifest(extra = {}) {
  const manifest = {
    description: "Isolated committee-size gas sensitivity for quorum-finalizing submitVote().",
    outputRoot: OUT_ROOT,
    kList: K_LIST,
    runs: RUNS,
    devGasLimit: DEV_GAS_LIMIT,
    txGasLimit: TX_GAS_LIMIT.toString(),
    overwriteExisting: false,
    existingResultsDir: path.join(ROOT, "results"),
    measuredAt: new Date().toISOString(),
    ...extra
  };
  fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2));
}

function compileContract(sourcePath, contractName) {
  const source = fs.readFileSync(sourcePath, "utf8");
  const input = {
    language: "Solidity",
    sources: { [path.basename(sourcePath)]: { content: source } },
    settings: {
      viaIR: true,
      optimizer: { enabled: true, runs: 200 },
      outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } }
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
  return { abi: compiled.abi, bytecode: `0x${compiled.evm.bytecode.object}` };
}

async function waitRpc(provider, attempts = 100) {
  for (let i = 0; i < attempts; i++) {
    try {
      await provider.send("eth_chainId", []);
      return;
    } catch (_err) {
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }
  throw new Error("geth RPC did not become reachable");
}

async function startIsolatedGeth() {
  const port = Number(process.env.GAS_RPC_PORT || (18545 + Math.floor(Math.random() * 1000)));
  const rpcUrl = process.env.GAS_RPC_URL || `http://127.0.0.1:${port}`;
  const rpc = new URL(rpcUrl);
  const datadir = path.join(OUT_ROOT, "geth-dev");
  fs.mkdirSync(datadir, { recursive: true });
  const gethLog = fs.createWriteStream(path.join(LOGS_DIR, "geth.log"), { flags: "a" });
  const args = [
    "--dev",
    "--datadir", datadir,
    "--ipcdisable",
    "--http",
    "--http.addr", rpc.hostname,
    "--http.port", rpc.port || String(port),
    "--http.api", "eth,net,web3,debug",
    "--http.vhosts", "*",
    "--dev.period", "0",
    "--dev.gaslimit", String(DEV_GAS_LIMIT),
    "--miner.gaslimit", String(DEV_GAS_LIMIT),
    "--verbosity", "2"
  ];
  log(`Starting isolated geth: ${GETH} ${args.join(" ")}`);
  const child = spawn(GETH, args, { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });
  child.stdout.pipe(gethLog);
  child.stderr.pipe(gethLog);
  const provider = new ethers.JsonRpcProvider(rpcUrl);
  await waitRpc(provider);
  return { provider, process: child, rpcUrl, datadir };
}

async function fundWallets(provider, wallets) {
  const accounts = await provider.send("eth_accounts", []);
  if (!accounts.length) {
    throw new Error("geth dev account is unavailable");
  }
  const devSigner = new ethers.NonceManager(await provider.getSigner(accounts[0]));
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

async function prepareRotation(contract, actors) {
  const k = actors.length;
  const threshold = BigInt(k);
  const maxTerm = await contract.maxTerm();
  const target = (maxTerm - 1n) * threshold;
  await (await contract.connect(actors[0].signer).incCurrentTermCount(target)).wait();
  const result = actors.map((a) => a.address).join(",");
  const quorum = Math.floor((k * 2) / 3) + 1;
  for (let j = 0; j < quorum; j++) {
    await (await contract.connect(actors[j].signer).submitTermResult(result)).wait();
  }
  return quorum;
}

function summarize(values) {
  if (!values.length) {
    return { samples: 0, mean: null, std: null, min: null, max: null };
  }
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

function toCsv(rows) {
  const header = "k,samples,mean_gas,std_gas,min_gas,max_gas,failures";
  const body = rows.map((row) => [
    row.k,
    row.samples,
    row.mean ?? "",
    row.std ?? "",
    row.min ?? "",
    row.max ?? "",
    row.failures
  ].join(","));
  return `${header}\n${body.join("\n")}\n`;
}

async function measureOne(rotationCompiled, devSigner, actors, k, runId) {
  const currentActors = actors.slice(0, k);
  const pks = Array.from({ length: k }, (_, i) => `pk-na-${k}-${i + 1}`);
  const contract = await deploy(rotationCompiled, devSigner, [
    currentActors.map((a) => a.address),
    pks
  ]);
  const quorum = await prepareRotation(contract, currentActors);
  const candidates = Array.from({ length: k }, () => ethers.Wallet.createRandom().address);
  for (const address of candidates) {
    await (await contract.connect(currentActors[0].signer).registerNA(
      address,
      `pk-${address}`
    )).wait();
  }
  const standardQ = Array.from({ length: k }, (_, idx) => idx === 0 ? 0 : 50);
  for (let j = 0; j < quorum - 1; j++) {
    await (await contract.connect(currentActors[j].signer).submitVote(
      candidates,
      standardQ,
      { gasLimit: TX_GAS_LIMIT }
    )).wait();
  }
  const finalQ = standardQ.slice();
  finalQ[0] = 100;
  const finalTx = await contract.connect(currentActors[quorum - 1].signer).submitVote(
    candidates,
    finalQ,
    { gasLimit: TX_GAS_LIMIT }
  );
  const receipt = await finalTx.wait();
  const parsedEvents = receipt.logs
    .map((entry) => {
      try {
        return contract.interface.parseLog(entry);
      } catch (_err) {
        return null;
      }
    })
    .filter(Boolean);
  const finalizedEvents = parsedEvents.filter((event) => event.name === "VotingFinalized");
  if (finalizedEvents.length !== 1) {
    throw new Error(`k=${k}, run=${runId}: expected one VotingFinalized event, got ${finalizedEvents.length}`);
  }
  return {
    k,
    runId,
    quorum,
    gasUsed: Number(receipt.gasUsed),
    txHash: receipt.hash,
    blockNumber: receipt.blockNumber,
    voteViolationEvents: parsedEvents.filter((event) => event.name === "VoteViolation").length
  };
}

async function main() {
  writeManifest({ status: "started" });
  if (!K_LIST.length) {
    throw new Error("COMMITTEE_K_LIST is empty after parsing");
  }
  const maxK = Math.max(...K_LIST);
  const rotationCompiled = compileContract(
    path.join(ROOT, "contracts/CARotationGas.sol"),
    "NARotationGas"
  );
  const geth = await startIsolatedGeth();
  const provider = geth.provider;
  const wallets = Array.from({ length: maxK }, () => ethers.Wallet.createRandom().connect(provider));
  const actors = wallets.map((wallet) => ({
    wallet,
    signer: new ethers.NonceManager(wallet),
    address: wallet.address
  }));
  const devSigner = await fundWallets(provider, wallets);
  const versionOutput = await new Promise((resolve) => {
    const child = spawn(GETH, ["version"]);
    let out = "";
    child.stdout.on("data", (data) => { out += data.toString(); });
    child.on("close", () => resolve(out.trim()));
  });

  const samples = {};
  const failures = [];
  for (const k of K_LIST) {
    samples[k] = [];
    for (let runId = 1; runId <= RUNS; runId++) {
      try {
        log(`Measuring k=${k}, run=${runId}/${RUNS}`);
        const sample = await measureOne(rotationCompiled, devSigner, actors, k, runId);
        samples[k].push(sample);
        log(`k=${k}, run=${runId}: gas=${sample.gasUsed}`);
      } catch (err) {
        const failure = { k, runId, error: String(err && err.stack ? err.stack : err) };
        failures.push(failure);
        log(`FAILED k=${k}, run=${runId}: ${failure.error}`);
      }
    }
  }

  const summary = K_LIST.map((k) => {
    const stats = summarize(samples[k].map((sample) => sample.gasUsed));
    return {
      k,
      ...stats,
      failures: failures.filter((failure) => failure.k === k).length
    };
  });
  const result = {
    environment: {
      geth: versionOutput,
      solc: solc.version(),
      rpcUrl: geth.rpcUrl,
      runs: RUNS,
      kList: K_LIST,
      optimizer: "enabled, runs=200",
      devGasLimit: DEV_GAS_LIMIT,
      txGasLimit: TX_GAS_LIMIT.toString(),
      measuredAt: new Date().toISOString()
    },
    rawSamples: samples,
    failures,
    summary
  };
  fs.writeFileSync(path.join(RESULTS_DIR, "committee_size_gas_sensitivity.json"), JSON.stringify(result, null, 2));
  fs.writeFileSync(path.join(RESULTS_DIR, "committee_size_gas_sensitivity.csv"), toCsv(summary));
  writeManifest({
    status: failures.length ? "completed_with_failures" : "completed",
    environment: result.environment,
    resultFiles: {
      json: path.join(RESULTS_DIR, "committee_size_gas_sensitivity.json"),
      csv: path.join(RESULTS_DIR, "committee_size_gas_sensitivity.csv")
    },
    generatedAddresses: actors.map((actor) => actor.address)
  });
  log("=== Summary ===");
  for (const row of summary) {
    log(`k=${row.k}: samples=${row.samples}, mean=${row.mean}, std=${row.std}, min=${row.min}, max=${row.max}, failures=${row.failures}`);
  }
  if (geth.process) {
    geth.process.kill("SIGTERM");
  }
  if (failures.length) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  try {
    writeManifest({ status: "failed", error: String(err && err.stack ? err.stack : err) });
    log(`FATAL: ${String(err && err.stack ? err.stack : err)}`);
  } catch (_ignored) {
    // Keep the original failure path simple.
  }
  process.exit(1);
});
