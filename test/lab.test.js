import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULTS, OWN, begin, clean, fromQuery, open, save, sizesOf, summary, toQuery, trial, update } from '../src/lab.js';
import { Network, makeData, rng, see } from '../src/network.js';

test('settings survive the way through an address', () => {
  const wanted = clean({ data: 'Spirals', layers: 3, width: 12, act: 'relu', optimiser: 'sgd', rate: 0.03, l2: 0.001, batch: 32, noise: 0, seed: 42, inputs: ['x', 'sine of y'] });
  assert.deepEqual(fromQuery(toQuery(wanted)), wanted);
  assert.equal(toQuery(clean({})), '');
});
test('wrong settings fall back to the defaults', () => {
  assert.deepEqual(clean({ data: 'Cats', layers: 99, rate: 'fast', seed: -4, inputs: ['z'] }), DEFAULTS);
  assert.deepEqual(clean(), DEFAULTS);
});
test('the same start gives the same training', () => {
  const settings = clean({ batch: 32, seed: 9 }), runs = [begin(settings), begin(settings)];
  for (const run of runs) for (let i = 0; i < 25; i++) update(run, settings);
  assert.deepEqual(runs[0].net.w, runs[1].net.w);
});
test('every optimiser lowers the loss', () => {
  for (const [optimiser, rate] of [['adam', 0.01], ['momentum', 0.1], ['sgd', 0.3]]) {
    const settings = clean({ data: 'Blobs', optimiser, rate }), run = begin(settings), before = run.net.evaluate(run.test).loss;
    for (let i = 0; i < 200; i++) update(run, settings);
    assert.ok(run.net.evaluate(run.test).loss < before / 2, optimiser);
  }
});
test('one plain step moves a weight against its slope', () => {
  const random = rng(2), net = new Network([2, 3, 1], 'tanh', random), data = makeData('Moons', 10, 0, random), slope = net.gradient(data)[0][1][0], before = net.w[0][1][0];
  net.train(data, 0.1, { optimiser: 'sgd' });
  assert.ok(Math.abs(net.w[0][1][0] - (before - 0.1 * slope)) < 1e-12);
});
test('the pull to zero shrinks weights but not biases', () => {
  const net = new Network([1, 1], 'tanh', () => 0.5), other = new Network([1, 1], 'tanh', () => 0.5), data = [{ x: [0], y: 1 }];
  net.w[0][0][0] = other.w[0][0][0] = 2;
  net.train(data, 0.1, { optimiser: 'sgd', l2: 0.5 });
  other.train(data, 0.1, { optimiser: 'sgd' });
  assert.ok(Math.abs(net.w[0][0][0] - 1.9) < 1e-12 && other.w[0][0][0] === 2);
  assert.equal(net.b[0][0], other.b[0][0]);
});
test('a line cannot separate rings, but squares of x and y can', () => {
  const line = clean({ layers: 0, rate: 0.1 });
  assert.ok(trial(line, 400).accuracy < 0.75);
  assert.ok(trial(clean({ ...line, inputs: ['x squared', 'y squared'] }), 400).accuracy > 0.95);
});
test('a saved network gives the same answers when opened', () => {
  const settings = clean({ inputs: ['x', 'y', 'x times y'], layers: 1 }), run = begin(settings);
  for (let i = 0; i < 10; i++) update(run, settings);
  const back = open(save(run.net, settings));
  assert.deepEqual(back.settings, settings);
  assert.equal(back.net.step, 10);
  assert.equal(back.net.predict(see([0.3, -0.2], settings.inputs)), run.net.predict(see([0.3, -0.2], settings.inputs)));
});
test('files that are not saved networks are refused', () => {
  const settings = clean({}), good = JSON.parse(save(begin(settings).net, settings));
  for (const bad of ['hello', '{}', 'null', JSON.stringify({ ...good, weights: [] }), JSON.stringify({ ...good, biases: good.biases.map((r) => r.map(() => 'x')) }), JSON.stringify({ ...good, settings: { ...good.settings, width: 4 } })])
    assert.throws(() => open(bad), /saved network|do not fit/);
});
test('own points need no unseen points', () => {
  const run = begin(clean({ data: OWN }), [{ x: [0.1, 0.2], y: 1 }]);
  assert.equal(run.train.length, 1);
  assert.equal(run.test.length, 0);
});
test('sizes, number of weights and summary', () => {
  assert.deepEqual(sizesOf(clean({ layers: 2, width: 4 })), [2, 4, 4, 1]);
  assert.equal(new Network([2, 8, 8, 1]).parameters, 24 + 72 + 9);
  const s = summary([{ accuracy: 0.5, loss: 1, trainAccuracy: 0.7 }, { accuracy: 1, loss: 0, trainAccuracy: 1 }]);
  assert.deepEqual([s.mean, s.low, s.high, s.loss], [0.75, 0.5, 1, 0.5]);
  assert.ok(Math.abs(s.gap - 0.1) < 1e-12);
});
const numbers = (net) => [...net.w.flat(2), ...net.b.flat()],
  moved = (net, before) => Math.max(...numbers(net).map((v, i) => Math.abs(v - before[i])));
test('a change of optimiser while training starts Adam anew', () => {
  // The first step of Adam is as large as the learning rate at most, whatever the slope and whatever came before.
  for (const first of ['momentum', 'sgd']) {
    const settings = clean({ optimiser: first }), run = begin(settings);
    for (let i = 0; i < 300; i++) update(run, settings);
    const before = numbers(run.net), loss = run.net.evaluate(run.train).loss;
    update(run, { ...settings, optimiser: 'adam' });
    assert.ok(moved(run.net, before) <= settings.rate * 1.000001, `${first}: a number moved by ${moved(run.net, before)}`);
    assert.ok(run.net.evaluate(run.train).loss < loss + 0.05, `${first}: the loss jumped`);
    assert.equal(run.net.step, 301);
  }
});
test('a network opened from a file starts Adam anew and keeps its count of updates', () => {
  const settings = clean({}), run = begin(settings), file = JSON.parse(save(run.net, settings));
  const { net } = open(JSON.stringify({ ...file, step: 5000 })), before = numbers(net);
  net.train(run.train, settings.rate, settings);
  assert.ok(moved(net, before) <= settings.rate * 1.000001, `a number moved by ${moved(net, before)}`);
  assert.equal(net.step, 5001);
});
test('damaged saved networks are refused in plain words', () => {
  const settings = clean({ layers: 1 }), good = JSON.parse(save(begin(settings).net, settings));
  for (const bad of [
    { ...good, weights: [...good.weights, [[1]]], biases: [...good.biases, [0]] }, // one layer too many
    { ...good, biases: [...good.biases, 5] },
    { ...good, biases: [good.biases[0], 'a'] },
    { ...good, weights: [good.weights[0], ['abcdefgh']] },
    { ...good, settings: null },
  ])
    assert.throws(() => open(JSON.stringify(bad)), { name: 'Error', message: /saved network|do not fit/ });
});
test('settings that are no settings at all fall back to the defaults', () => {
  assert.deepEqual(clean(null), DEFAULTS);
  assert.deepEqual(clean({ inputs: 5 }), DEFAULTS);
  assert.deepEqual(clean('x'), DEFAULTS);
});
