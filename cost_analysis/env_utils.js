const fs = require("fs");
const path = require("path");

const COST_ANALYSIS_ROOT = path.resolve(__dirname);

function loadDotEnv() {
  const envPath = path.join(COST_ANALYSIS_ROOT, ".env");
  if (!fs.existsSync(envPath)) {
    return;
  }

  const lines = fs.readFileSync(envPath, "utf8").split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }

    const eq = trimmed.indexOf("=");
    if (eq === -1) {
      continue;
    }

    const key = trimmed.slice(0, eq).trim();
    let value = trimmed.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }

    if (!process.env[key]) {
      process.env[key] = value;
    }
  }
}

function parseCommaSeparatedKeys(raw) {
  if (!raw) {
    return [];
  }
  return raw
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

function readPrivateKeysFromEnv(options) {
  const {
    commaSeparatedVar,
    indexedPrefix,
    expectedCount,
    label,
  } = options;

  const keys = parseCommaSeparatedKeys(process.env[commaSeparatedVar]);
  if (keys.length >= expectedCount) {
    return keys.slice(0, expectedCount);
  }

  if (indexedPrefix) {
    const indexedKeys = [];
    for (let i = 1; i <= expectedCount; i += 1) {
      const value = process.env[`${indexedPrefix}_${i}`];
      if (value) {
        indexedKeys.push(value.trim());
      }
    }
    if (indexedKeys.length >= expectedCount) {
      return indexedKeys.slice(0, expectedCount);
    }
  }

  throw new Error(
    `Missing ${label}. Copy cost_analysis/.env.example to cost_analysis/.env and set ` +
      `${commaSeparatedVar}` +
      (indexedPrefix ? ` or ${indexedPrefix}_1..${indexedPrefix}_${expectedCount}` : "") +
      "."
  );
}

function readSinglePrivateKey(envVar, label) {
  const value = process.env[envVar];
  if (!value) {
    throw new Error(
      `Missing ${label}. Copy cost_analysis/.env.example to cost_analysis/.env and set ${envVar}.`
    );
  }
  return value.trim();
}

loadDotEnv();

module.exports = {
  COST_ANALYSIS_ROOT,
  loadDotEnv,
  parseCommaSeparatedKeys,
  readPrivateKeysFromEnv,
  readSinglePrivateKey,
};
