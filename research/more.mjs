// How often one training run misleads, and how fast the attention head learns. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
//   node research/more.mjs      reads research/results.json, writes research/more.json (under a minute)
import { readFileSync, writeFileSync } from 'node:fs';
import { Attention, makeRow } from '../src/attention.js';
import { rng } from '../src/network.js';

const { results } = JSON.parse(readFileSync(new URL('results.json', import.meta.url))),
  mean = (list) => list.reduce((t, v) => t + v, 0) / list.length,
  spread = (list) => Math.sqrt(list.reduce((t, v) => t + (v - mean(list)) ** 2, 0) / (list.length - 1)),
  round = (v, d = 4) => Number(v.toFixed(d));

// 1. Two designs, one run each, same random start. How often does the one that is better on average lose, or draw?
const pairs = [];
for (const pattern of new Set(results.map((r) => r.pattern))) {
  const rows = results.filter((r) => r.pattern === pattern && r.design !== 'No hidden layer');
  for (const [i, a] of rows.entries())
    for (const b of rows.slice(i + 1)) {
      const [good, bad] = a.mean >= b.mean ? [a, b] : [b, a],
        gap = good.mean - bad.mean;
      if (gap < 0.005) continue;
      const lost = good.accuracies.filter((v, k) => v < bad.accuracies[k]).length,
        tied = good.accuracies.filter((v, k) => v === bad.accuracies[k]).length;
      pairs.push({ pattern, better: good.design, worse: bad.design, gap: round(gap), wrong: lost / good.accuracies.length, equal: tied / good.accuracies.length });
    }
}
const groups = [
  ['0.5 to 2 points', 0.005, 0.02],
  ['2 to 5 points', 0.02, 0.05],
  ['More than 5 points', 0.05, 1],
].map(([name, from, to]) => {
  const list = pairs.filter((p) => p.gap >= from && p.gap < to);
  return { name, pairs: list.length, wrong: round(mean(list.map((p) => p.wrong))), equal: round(mean(list.map((p) => p.equal))) };
});

// 2. The attention head from 20 random starts, and the same head when it may only look everywhere equally
const STARTS = 20,
  AT = [0, 50, 100, 200, 400, 800];
const attention = [false, true].map((blind) => {
  const runs = Array.from({ length: STARTS }, (_, s) => {
    const random = rng(s + 1),
      head = new Attention(random),
      check = Array.from({ length: 1000 }, () => makeRow(random));
    if (blind) head.match = () => 0;
    const seen = [];
    for (let step = 0; step <= AT.at(-1); step++) {
      if (AT.includes(step))
        seen.push({ accuracy: head.evaluate(check).accuracy, look: mean(check.map((r) => head.forward(r).looks[r.ask])) });
      head.train(Array.from({ length: 16 }, () => makeRow(random)), 0.03);
    }
    return seen;
  });
  return {
    head: blind ? 'Looks everywhere equally' : 'Learns where to look',
    points: AT.map((updates, i) => ({
      updates,
      accuracy: round(mean(runs.map((r) => r[i].accuracy))),
      spread: round(spread(runs.map((r) => r[i].accuracy))),
      lowest: round(Math.min(...runs.map((r) => r[i].accuracy))),
      onRightCard: round(mean(runs.map((r) => r[i].look))),
    })),
  };
});
writeFileSync(new URL('more.json', import.meta.url), JSON.stringify({ groups, pairs, attention }, null, 1) + '\n');
console.table(groups);
for (const a of attention) console.log(a.head), console.table(a.points);
