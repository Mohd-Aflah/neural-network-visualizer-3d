import test from 'node:test';
import assert from 'node:assert/strict';
import { Network, DATASETS, makeData, rng } from '../src/network.js';
test('backpropagation matches numerical gradients', () => {
  const r = rng(3),
    net = new Network([2, 5, 4, 1], 'tanh', r),
    data = makeData('Rings', 12, 0.1, r),
    g = net.gradient(data),
    h = 1e-5;
  net.w.forEach((L, l) =>
    L.forEach((row, j) => {
      for (let i = 0; i <= row.length; i++) {
        const nudge = (d) => {
          if (i < row.length) row[i] += d;
          else net.b[l][j] += d;
        };
        nudge(h);
        const up = net.evaluate(data).loss;
        nudge(-2 * h);
        const dn = net.evaluate(data).loss;
        nudge(h);
        assert.ok(Math.abs((up - dn) / 2 / h - g[l][j][i]) < 1e-7);
      }
    }),
  );
});
for (const [name, floor] of [
  ['Rings', 0.97],
  ['Checkers', 0.93],
  ['Moons', 0.97],
  ['Spirals', 0.93],
])
  test(`learns ${name} and scores well on unseen points`, () => {
    const r = rng(7),
      data = makeData(name, 240, 0.1, r),
      unseen = makeData(name, 400, 0.1, r),
      net = new Network([2, 10, 10, 1], 'tanh', r);
    for (let i = 0; i < 1500; i++) net.train(data, 0.02);
    const { accuracy } = net.evaluate(unseen);
    assert.ok(accuracy >= floor, `accuracy ${accuracy}`);
  });
test('all points stay on the board', () => {
  const r = rng(1);
  for (const n in DATASETS) for (const p of makeData(n, 500, 0.3, r)) assert.ok(p.x.every((v) => Math.abs(v) <= 1.1));
});
