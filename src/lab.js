// Settings, saved networks and comparisons: everything about an experiment that needs no page. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Network, DATASETS, INPUTS, makeData, rng, see } from './network.js';

export const OWN = 'My own points';
export const CHOICES = {
  data: [...Object.keys(DATASETS), OWN],
  layers: [0, 1, 2, 3],
  width: [1, 2, 3, 4, 6, 8, 12],
  act: ['tanh', 'relu'],
  optimiser: ['adam', 'momentum', 'sgd'],
  rate: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
  l2: [0, 0.0001, 0.001, 0.01],
  batch: [8, 32, 240],
  noise: [0, 0.1, 0.2, 0.3, 0.4],
};
export const DEFAULTS = {
  data: 'Rings',
  layers: 2,
  width: 8,
  act: 'tanh',
  optimiser: 'adam',
  rate: 0.01,
  l2: 0,
  batch: 240,
  noise: 0.1,
  seed: 1,
  inputs: ['x', 'y'],
};

/** Keeps every setting that is allowed and falls back to the default for the rest. */
export function clean(raw) {
  raw ??= {};
  const out = { ...DEFAULTS, inputs: [...DEFAULTS.inputs] };
  for (const [name, allowed] of Object.entries(CHOICES)) {
    const found = allowed.find((v) => String(v) === String(raw[name]));
    if (found !== undefined) out[name] = found;
  }
  const seed = Math.trunc(Number(raw.seed));
  if (raw.seed !== undefined && raw.seed !== '' && seed >= 0 && seed <= 999999) out.seed = seed;
  const inputs = Object.keys(INPUTS).filter((name) => Array.isArray(raw.inputs) && raw.inputs.includes(name));
  if (inputs.length) out.inputs = inputs;
  return out;
}
/** Settings as the part of an address after "?". Defaults are left out, so that the address stays short. */
export function toQuery(settings) {
  const q = new URLSearchParams();
  for (const [name, value] of Object.entries(settings)) {
    const text = String(value);
    if (text !== String(DEFAULTS[name])) q.set(name, text);
  }
  return q.toString();
}
export function fromQuery(text) {
  const raw = Object.fromEntries(new URLSearchParams(text));
  if (raw.inputs) raw.inputs = raw.inputs.split(',');
  return clean(raw);
}

export const sizesOf = ({ inputs, layers, width }) => [inputs.length, ...Array(layers).fill(width), 1];

/** Points and an untrained network. The same settings and seed always give the same start. */
export function begin(settings, own = []) {
  const random = rng(settings.seed),
    points = settings.data === OWN ? own : makeData(settings.data, 240, settings.noise, random),
    unseen = settings.data === OWN ? [] : makeData(settings.data, 400, settings.noise, random),
    net = new Network(sizesOf(settings), settings.act, random);
  return { net, random, points, unseen, train: asInputs(points, settings), test: asInputs(unseen, settings) };
}
export const asInputs = (points, { inputs }) => points.map(({ x, y }) => ({ x: see(x, inputs), y }));

/** One update on a random part of the training points, or on all of them. */
export function update(run, settings) {
  const { train, net, random } = run;
  const part =
    settings.batch >= train.length
      ? train
      : Array.from({ length: settings.batch }, () => train[Math.floor(random() * train.length)]);
  net.train(part, settings.rate, settings);
}

/** Trains once and returns how well unseen points are told apart. */
export function trial(settings, steps) {
  const run = begin(settings);
  for (let i = 0; i < steps; i++) update(run, settings);
  const test = run.net.evaluate(run.test);
  return { accuracy: test.accuracy, loss: test.loss, trainAccuracy: run.net.evaluate(run.train).accuracy };
}
export function summary(trials) {
  const right = trials.map((t) => t.accuracy).sort((a, b) => a - b),
    mean = (list) => list.reduce((t, v) => t + v, 0) / list.length;
  return {
    mean: mean(right),
    low: right[0],
    high: right.at(-1),
    loss: mean(trials.map((t) => t.loss)),
    gap: mean(trials.map((t) => t.trainAccuracy - t.accuracy)),
  };
}

/** A trained network as text, with the settings needed to use it again. */
export const save = (net, settings) =>
  JSON.stringify({ kind: 'neural-network-visualizer-3d', settings, step: net.step, weights: net.w, biases: net.b }, null, 1);

/** Reads a saved network. Throws an error in plain words when the file does not fit. */
export function open(text) {
  let file;
  try {
    file = JSON.parse(text);
  } catch {
    throw new Error('This file is not a saved network.');
  }
  if (file?.kind !== 'neural-network-visualizer-3d') throw new Error('This file is not a saved network.');
  const settings = clean(file.settings),
    net = new Network(sizesOf(settings), settings.act, () => 0.5),
    number = (v) => typeof v === 'number' && Number.isFinite(v),
    list = (v, length) => Array.isArray(v) && v.length === length,
    fits =
      list(file.weights, net.w.length) &&
      list(file.biases, net.w.length) &&
      net.w.every((L, l) => list(file.weights[l], L.length) && list(file.biases[l], L.length) && file.biases[l].every(number)) &&
      net.w.every((L, l) => L.every((row, j) => list(file.weights[l][j], row.length) && file.weights[l][j].every(number)));
  if (!fits) throw new Error('The weights in this file do not fit its settings.');
  net.w = file.weights;
  net.b = file.biases;
  net.step = Number.isInteger(file.step) && file.step >= 0 ? file.step : 0;
  return { net, settings };
}
