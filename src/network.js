// A small neural network with backpropagation, written from scratch.
// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
export function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const ACT = { tanh: [Math.tanh, (y) => 1 - y * y], relu: [(x) => Math.max(0, x), (y) => (y > 0 ? 1 : 0)] };
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class Network {
  /** sizes, for example [2, 8, 6, 1]. The output is a probability between 0 and 1. */
  constructor(sizes, activation = 'tanh', random = Math.random) {
    this.sizes = sizes;
    this.act = ACT[activation];
    this.step = 0;
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    this.w = sizes
      .slice(1)
      .map((n, l) =>
        Array.from({ length: n }, () =>
          Array.from({ length: sizes[l] }, () => normal() * Math.sqrt((activation === 'relu' ? 2 : 1) / sizes[l])),
        ),
      );
    this.b = sizes.slice(1).map((n) => new Array(n).fill(0));
    const zero = () => this.w.map((L) => L.map((r) => new Array(r.length + 1).fill(0)));
    this.m = zero();
    this.v = zero();
  }
  /** Returns the activations of every layer, input first. */
  forward(x) {
    const out = [x],
      last = this.w.length - 1;
    for (let l = 0; l <= last; l++) {
      const a = out[l],
        L = this.w[l],
        b = this.b[l],
        next = new Array(L.length);
      for (let j = 0; j < L.length; j++) {
        const row = L[j];
        let z = b[j];
        for (let i = 0; i < a.length; i++) z += row[i] * a[i];
        next[j] = l === last ? sigmoid(z) : this.act[0](z);
      }
      out.push(next);
    }
    return out;
  }
  predict(x) {
    return this.forward(x).at(-1)[0];
  }
  /** Average cross-entropy gradient. Each neuron's row holds its weights, then its bias. */
  gradient(data) {
    const g = this.w.map((L) => L.map((r) => new Array(r.length + 1).fill(0)));
    for (const { x, y } of data) {
      const a = this.forward(x);
      let d = [a.at(-1)[0] - y];
      for (let l = this.w.length - 1; l >= 0; l--) {
        const prev = a[l],
          next = l ? new Array(prev.length).fill(0) : null;
        this.w[l].forEach((row, j) => {
          for (let i = 0; i < row.length; i++) {
            g[l][j][i] += (d[j] * prev[i]) / data.length;
            if (next) next[i] += d[j] * row[i];
          }
          g[l][j][row.length] += d[j] / data.length;
        });
        if (next) d = next.map((s, i) => s * this.act[1](prev[i]));
      }
    }
    return g;
  }
  /**
   * One update of all weights. optimiser: 'adam', 'momentum' or 'sgd' (plain gradient descent).
   * l2 pulls every weight, but no bias, towards zero: it adds l2 times the weight to its gradient.
   */
  train(data, rate = 0.01, { optimiser = 'adam', l2 = 0 } = {}) {
    // The running averages belong to one optimiser. When it changes they start at zero again, and Adam corrects them
    // by the count of its own updates since then, not by the count of all updates.
    if (optimiser !== this.optimiser) {
      this.optimiser = optimiser;
      this.since = 0;
      for (const L of [...this.m, ...this.v]) for (const r of L) r.fill(0);
    }
    this.step++;
    const g = this.gradient(data),
      t = ++this.since,
      c1 = 1 - 0.9 ** t,
      c2 = 1 - 0.999 ** t;
    g.forEach((L, l) =>
      L.forEach((r, j) =>
        r.forEach((plain, i) => {
          const isWeight = i < this.w[l][j].length,
            gi = isWeight ? plain + l2 * this.w[l][j][i] : plain;
          let d = rate * gi;
          if (optimiser === 'momentum') d = rate * (this.m[l][j][i] = 0.9 * this.m[l][j][i] + gi);
          if (optimiser === 'adam') {
            const m = (this.m[l][j][i] = 0.9 * this.m[l][j][i] + 0.1 * gi),
              v = (this.v[l][j][i] = 0.999 * this.v[l][j][i] + 0.001 * gi * gi);
            d = (rate * (m / c1)) / (Math.sqrt(v / c2) + 1e-8);
          }
          if (isWeight) this.w[l][j][i] -= d;
          else this.b[l][j] -= d;
        }),
      ),
    );
  }
  get parameters() {
    return this.w.flat(2).length + this.b.flat().length;
  }
  evaluate(data) {
    let loss = 0,
      right = 0;
    for (const { x, y } of data) {
      const p = Math.min(1 - 1e-12, Math.max(1e-12, this.predict(x)));
      loss -= y ? Math.log(p) : Math.log(1 - p);
      right += p > 0.5 === !!y;
    }
    return { loss: loss / data.length, accuracy: right / data.length };
  }
}
/** What the network may see of a point (a, b). The first two are the point itself. */
export const INPUTS = {
  x: ([a]) => a,
  y: ([, b]) => b,
  'x squared': ([a]) => a * a,
  'y squared': ([, b]) => b * b,
  'x times y': ([a, b]) => a * b,
  'sine of x': ([a]) => Math.sin(Math.PI * a),
  'sine of y': ([, b]) => Math.sin(Math.PI * b),
};
export const see = (point, inputs) => inputs.map((name) => INPUTS[name](point));

/** Two-class point sets inside the square from -1 to 1. */
export const DATASETS = {
  Blobs: (r, n) => {
    const y = r() < 0.5 ? 1 : 0,
      far = Math.sqrt(-2 * Math.log(1 - r())) * 0.13,
      a = r() * 2 * Math.PI,
      keep = (v) => Math.max(-1, Math.min(1, v));
    return { x: [far * Math.cos(a), far * Math.sin(a)].map((v) => keep(v + (y ? 0.42 : -0.42) + n * (r() - 0.5))), y };
  },
  Stripes: (r, n) => {
    const x = [r() * 1.9 - 0.95, r() * 1.9 - 0.95],
      y = Math.floor((x[0] + x[1] + 2) / 0.8) % 2;
    return { x: x.map((v) => v + n * (r() - 0.5) * 0.4), y };
  },
  Rings: (r, n) => {
    const y = r() < 0.5 ? 1 : 0,
      a = r() * 2 * Math.PI,
      d = (y ? r() * 0.38 : 0.6 + r() * 0.3) + n * (r() - 0.5);
    return { x: [d * Math.cos(a), d * Math.sin(a)], y };
  },
  Spirals: (r, n) => {
    const y = r() < 0.5 ? 1 : 0,
      t = Math.sqrt(r()),
      a = t * 3 * Math.PI + y * Math.PI;
    return { x: [t * 0.92 * Math.cos(a) + n * (r() - 0.5) * 0.6, t * 0.92 * Math.sin(a) + n * (r() - 0.5) * 0.6], y };
  },
  Checkers: (r, n) => {
    const s = () => (r() < 0.5 ? -1 : 1) * (0.1 + r() * 0.8),
      x = [s(), s()],
      y = x[0] * x[1] > 0 ? 1 : 0;
    return { x: x.map((v) => v + n * (r() - 0.5) * 0.8), y };
  },
  Moons: (r, n) => {
    const y = r() < 0.5 ? 1 : 0,
      a = r() * Math.PI,
      x = y
        ? [Math.cos(a) * 0.55 - 0.25, Math.sin(a) * 0.7 - 0.2]
        : [0.25 - Math.cos(a) * 0.55, 0.2 - Math.sin(a) * 0.7];
    return { x: x.map((v) => v + n * (r() - 0.5)), y };
  },
};
export const makeData = (name, count, noise, random) =>
  Array.from({ length: count }, () => DATASETS[name](random, noise));
