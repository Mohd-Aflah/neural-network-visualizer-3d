// The comparison in the paper: every design on every pattern from 20 random starts. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
//   node research/compare.mjs      writes research/results.json (one process for each pattern, about a minute)
import { fork } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { clean, trial } from '../src/lab.js';
import { Network } from '../src/network.js';
import { sizesOf, summary } from '../src/lab.js';

const STARTS = 20,
  STEPS = 1000,
  PATTERNS = ['Blobs', 'Stripes', 'Rings', 'Spirals', 'Checkers', 'Moons'],
  DESIGNS = {
    'No hidden layer': { layers: 0 },
    '1 layer of 4': { layers: 1, width: 4 },
    '1 layer of 12': { layers: 1, width: 12 },
    '2 layers of 8': { layers: 2, width: 8 },
    '2 layers of 8, ReLU': { layers: 2, width: 8, act: 'relu' },
    '2 layers of 8, plain descent': { layers: 2, width: 8, optimiser: 'sgd', rate: 0.1 },
    '2 layers of 8, with sines': { layers: 2, width: 8, inputs: ['x', 'y', 'sine of x', 'sine of y'] },
    '3 layers of 12': { layers: 3, width: 12 },
  };
const pattern = process.argv[2];
if (pattern) {
  const rows = Object.entries(DESIGNS).map(([design, d]) => {
    const settings = clean({ ...d, data: pattern }),
      runs = Array.from({ length: STARTS }, (_, i) => trial({ ...settings, seed: i + 1 }, STEPS)),
      s = summary(runs),
      spread = Math.sqrt(runs.reduce((t, r) => t + (r.accuracy - s.mean) ** 2, 0) / (STARTS - 1));
    return { pattern, design, parameters: new Network(sizesOf(settings), settings.act).parameters, ...s, spread, accuracies: runs.map((r) => r.accuracy) };
  });
  process.send(rows);
} else {
  const all = {},
    waiting = [...PATTERNS];
  await Promise.all(
    [0, 1, 2].map(async () => {
      while (waiting.length) {
        const name = waiting.shift();
        await new Promise((done, fail) =>
          fork(fileURLToPath(import.meta.url), [name]).on('message', (rows) => (all[name] = rows)).on('exit', (code) => (code ? fail(new Error(name)) : done())),
        );
      }
    }),
  );
  const results = PATTERNS.flatMap((name) => all[name]);
  writeFileSync(new URL('results.json', import.meta.url), JSON.stringify({ starts: STARTS, updates: STEPS, trainingPoints: 240, unseenPoints: 400, noise: 0.1, results }, null, 1) + '\n');
  for (const r of results) console.log(r.pattern.padEnd(9), r.design.padEnd(30), String(r.parameters).padStart(4), (r.mean * 100).toFixed(1), '±', (r.spread * 100).toFixed(1), `(${(r.low * 100).toFixed(1)} to ${(r.high * 100).toFixed(1)})`, r.loss.toFixed(3), (r.gap * 100).toFixed(1));
}
