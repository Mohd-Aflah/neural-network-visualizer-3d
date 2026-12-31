import test from 'node:test';
import assert from 'node:assert/strict';
import { Network, DATASETS, INPUTS, makeData, rng, see } from '../src/network.js';
const near = (a, b, t) => assert.ok(Math.abs(a - b) <= t, `${a} is not within ${t} of ${b}`);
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
test('backpropagation matches numerical gradients with ReLU, without a hidden layer and with three of them', () => {
  for (const [sizes, activation] of [
    [[2, 6, 5, 1], 'relu'],
    [[2, 1], 'tanh'],
    [[7, 12, 12, 12, 1], 'tanh'],
  ]) {
    const r = rng(3),
      net = new Network(sizes, activation, r),
      data = Array.from({ length: 9 }, () => ({ x: sizes.slice(0, 1).flatMap((n) => Array.from({ length: n }, () => r() * 2 - 1)), y: r() < 0.5 ? 1 : 0 })),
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
          near(g[l][j][i], (up - dn) / 2 / h, 1e-7);
        }
      }),
    );
  }
});
test('the answer of a small network is the one worked out by hand', () => {
  const net = new Network([2, 2, 1], 'tanh', rng(1));
  net.w = [[[0.5, -0.25], [1.5, 2]], [[2, -1]]];
  net.b = [[0.1, -0.2], [0.3]];
  // 0.5 - 0.5 + 0.1 = 0.1 and 1.5 + 4 - 0.2 = 5.3, then 2 tanh(0.1) - tanh(5.3) + 0.3 = -0.500614
  const [, hidden, [answer]] = net.forward([1, 2]);
  near(hidden[0], 0.099668, 1e-6);
  near(hidden[1], 0.99995, 1e-6);
  near(answer, 0.377396, 1e-6);
  // With ReLU a neuron below zero passes nothing on: 0.1 and 0, then sigmoid(0.2 + 0.3)
  const relu = new Network([2, 2, 1], 'relu', rng(1));
  relu.w = net.w;
  relu.b = [[0.1, -6], [0.3]];
  near(relu.predict([1, 2]), 0.622459, 1e-6);
});
test('a network that knows nothing answers one half, with a loss of ln 2', () => {
  const net = new Network([2, 3, 1], 'tanh', rng(1));
  net.w = net.w.map((L) => L.map((row) => row.map(() => 0)));
  const { loss, accuracy } = net.evaluate([{ x: [0.3, 0.4], y: 1 }, { x: [0.1, 0.2], y: 0 }, { x: [-0.5, 0.2], y: 0 }]);
  near(loss, Math.LN2, 1e-12);
  near(accuracy, 2 / 3, 1e-12); // one half does not count as a 1
});
test('three updates of Momentum and of Adam follow the formulas of the documentation', () => {
  for (const optimiser of ['momentum', 'adam']) {
    const random = rng(6),
      net = new Network([2, 3, 1], 'tanh', random),
      data = makeData('Moons', 20, 0.1, random),
      [rate, l2] = [0.05, 0.01];
    let [m, v, weight] = [0, 0, net.w[0][2][1]];
    for (let t = 1; t <= 3; t++) {
      const g = net.gradient(data)[0][2][1] + l2 * weight;
      if (optimiser === 'momentum') {
        m = 0.9 * m + g;
        weight -= rate * m;
      } else {
        m = 0.9 * m + 0.1 * g;
        v = 0.999 * v + 0.001 * g * g;
        weight -= (rate * (m / (1 - 0.9 ** t))) / (Math.sqrt(v / (1 - 0.999 ** t)) + 1e-8);
      }
      net.train(data, rate, { optimiser, l2 });
      near(net.w[0][2][1], weight, 1e-12);
    }
  }
});
test('the seven inputs are what their names say', () => {
  assert.deepEqual(see([0.5, -0.5], Object.keys(INPUTS)), [0.5, -0.5, 0.25, 0.25, -0.25, 1, -1]);
});
test('without noise the points follow their pattern, and both classes come about equally often', () => {
  const points = (name) => makeData(name, 2000, 0, rng(5));
  for (const name in DATASETS) {
    const ones = points(name).filter((p) => p.y === 1).length;
    assert.ok(ones > 800 && ones < 1200 && points(name).every((p) => p.y === 0 || p.y === 1), `${name}: ${ones} of 2000`);
  }
  for (const { x, y } of points('Rings')) assert.ok(y ? Math.hypot(...x) < 0.38 : Math.hypot(...x) >= 0.6 && Math.hypot(...x) <= 0.9);
  for (const { x, y } of points('Checkers')) assert.equal(y, x[0] * x[1] > 0 ? 1 : 0);
  const blobs = points('Blobs').filter((p) => p.y === 1);
  for (const k of [0, 1]) near(blobs.reduce((t, p) => t + p.x[k], 0) / blobs.length, 0.42, 0.02);
});
