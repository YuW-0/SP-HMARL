// NA/na-batch-rotation.js
// Simulate batched NA submitTermResult calls across multiple rotation rounds, measuring average latency and gas.
// Uses web3.js; deploy the contract and configure the ABI and contract address first.

const exrr = require('./NARotationContract');
const contract = exrr.myContract;
const web3 = exrr.web3;

// Inject debug_traceCall support into web3 for measuring pure contract execution time.
if (typeof web3.eth.traceCall !== 'function') {
  web3.eth.extend({
    methods: [
      {
        name: 'traceCall',
        call: 'debug_traceCall',
        params: 3
      }
    ]
  });
}

// NA accounts. Prefer importing private keys into web3.eth.accounts.wallet.
const NA_accounts = [
  '0xb952c28b5f63Ac983662C4c7EDdbEEA86162d3a8',
  '0x50BB5Fbbc02c69B2E133d39fd5F0E6E5Db297A10',
  '0x981ba6c681e196B38c65A73573b62Cf43FcCee16',
  '0x20339fBE40A1e20b603EEcd57397445a7764ad89',
  '0x31602EeBdc7B1489a29e64394C3F24E75B4F3D76'
];

// ====== Main flow ======
async function main() {
  let totalGas = 0;
  const rounds = 30;
  const Threshold = NA_accounts.length;
  const perRoundTimes = [];

  const maxTerm = parseInt(await contract.methods.maxTerm().call());

  for (let round = 0; round < rounds; round++) {
    console.log(`\n=== Rotation round ${round + 1} ===`);

    let termSubmittedCount = parseInt(await contract.methods.termSubmittedCount().call());
    console.log(`Current NA term-result submissions: ${termSubmittedCount}`);

    if (termSubmittedCount > 0) {
      console.log('Detected existing NA term-result submissions; forcing state reset...');

      const currentTerm = await contract.methods.currentTermCount().call();
      const maxTerm = await contract.methods.maxTerm().call();
      const threshold = await contract.methods.Threshold().call();

      const targetTerm = (parseInt(maxTerm) - 1) * parseInt(threshold);
      if (parseInt(currentTerm) < targetTerm) {
        console.log(`Setting term count from ${currentTerm} to ${targetTerm}`);
        await contract.methods.incCurrentTermCount(targetTerm - parseInt(currentTerm)).send({
          from: NA_accounts[0],
          gas: 1000000
        });
      }

      console.log('Triggering rotation update to reset all NA states...');
      try {
        await contract.methods.updateNAsAndTerm(
          NA_accounts,
          ['pk1', 'pk2', 'pk3', 'pk4', 'pk5'],
          parseInt(maxTerm)
        ).send({from: NA_accounts[0], gas: 5000000});
        console.log('Rotation update completed; all NA states were reset.');
      } catch (error) {
        console.log('Rotation update failed:', error.message);
        console.log('Skipping this test round.');
        perRoundTimes.push([]);
        continue;
      }

      await new Promise(resolve => setTimeout(resolve, 2000));
    }

    await contract.methods.incCurrentTermCount((maxTerm - 1) * Threshold).send({from: NA_accounts[0]});

    const resultStr = NA_accounts.join(',');

    const allUnsubmitted = await Promise.all(
      NA_accounts.map(na => contract.methods.termSubmitted(na).call())
    );

    if (allUnsubmitted.some(submitted => submitted)) {
      console.log('Warning: at least one NA is still marked as submitted; skipping this round.');
      perRoundTimes.push([]);
      continue;
    }

    const receipts = [];
    let gasSum = 0;
    const roundNATimes = [];

    for (let i = 0; i < NA_accounts.length; i++) {
      const na = NA_accounts[i];
      console.log(`  Submitting NA ${i + 1}/${NA_accounts.length}: ${na}`);

      const method = contract.methods.submitTermResult(resultStr);

      let gasEstimate;
      try {
        gasEstimate = await method.estimateGas({from: na});
      } catch (error) {
        console.log(`     estimateGas failed: ${error.message}`);
        continue;
      }

      let naTimeMs = Number.NaN;
      const traceGas = Math.floor(Number(gasEstimate) * 2);
      const traceConfig = { tracer: 'callTracer', timeout: '30s' };
      const traceCallPayload = {
        from: na,
        to: contract.options.address,
        data: method.encodeABI(),
        gas: web3.utils.toHex(traceGas)
      };

      try {
        const naStartTime = process.hrtime.bigint();
        await web3.eth.traceCall(traceCallPayload, 'latest', traceConfig);
        const naEndTime = process.hrtime.bigint();
        naTimeMs = Number(naEndTime - naStartTime) / 1000000;
      } catch (traceError) {
        console.log(`     traceCall failed; pure execution time is unavailable: ${traceError.message}`);
      }

      try {
        const safeGas = Math.floor(Number(gasEstimate) * 3);
        const receipt = await method.send({from: na, gas: safeGas});
        roundNATimes.push(naTimeMs);
        receipts.push(receipt);
        gasSum += Number(receipt.gasUsed);

        if (Number.isFinite(naTimeMs)) {
          console.log(`     Success, gas: ${receipt.gasUsed}, execution time: ${naTimeMs.toFixed(2)}ms`);
        } else {
          console.log(`     Success, gas: ${receipt.gasUsed}`);
        }
      } catch (sendError) {
        console.log(`     Transaction send failed: ${sendError.message}`);
      }
    }

    totalGas += gasSum;
    perRoundTimes.push(roundNATimes);

    const displayTimes = roundNATimes.map(t => Number.isFinite(t) ? `${t.toFixed(2)}ms` : 'N/A');
    console.log('This-round timing breakdown:');
    console.log(`  Per-NA execution times: ${displayTimes.join(', ')}`);
    console.log(`This-round total gas: ${gasSum}`);
  }

  const roundAvgNATimes = perRoundTimes.map(times => {
    const validTimes = times.filter(Number.isFinite);
    if (validTimes.length === 0) {
      return 0;
    }
    return validTimes.reduce((sum, time) => sum + time, 0) / validTimes.length;
  });

  const allNATimes = perRoundTimes.flat().filter(Number.isFinite);
  const avgNATime = allNATimes.length
    ? allNATimes.reduce((sum, time) => sum + time, 0) / allNATimes.length
    : 0;

  console.log('\n=== Final statistics ===');
  console.log(`${rounds}-round average gas: ${Math.round(totalGas / rounds)}`);
  console.log(`Average per-NA isolated execution time: ${avgNATime.toFixed(2)}ms`);
  console.log(`Average per-NA execution cost: ${avgNATime.toFixed(2)}ms (chain execution time only)`);
  console.log(`NA count: ${NA_accounts.length}`);
  console.log(`Total test rounds: ${rounds}`);
  console.log(`Total NA executions: ${allNATimes.length}`);

  const chartData = {
    rounds: rounds,
    naCount: NA_accounts.length,
    roundNumbers: Array.from({length: rounds}, (_, i) => i + 1),
    avgNATimes: roundAvgNATimes,
    averages: {
      naTime: avgNATime
    }
  };

  const fs = require('fs');
  const path = require('path');
  const outputPath = path.join(__dirname, 'performance-data.json');
  fs.writeFileSync(outputPath, JSON.stringify(chartData, null, 2));
  console.log(`\nData exported to: ${outputPath}`);
}

main().catch(console.error);