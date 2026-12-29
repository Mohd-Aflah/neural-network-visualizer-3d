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
    this.w.forEach((L, l) => {
      const a = out[l];
      out.push(
        L.map((row, j) => {
          let z = this.b[l][j];
          for (let i = 0; i < a.length; i++) z += row[i] * a[i];
          return l === last ? sigmoid(z) : this.act[0](z);
        }),
      );
    });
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
  /** One Adam update. */
  train(data, rate = 0.01) {
    const g = this.gradient(data),
      t = ++this.step,
      c1 = 1 - 0.9 ** t,
      c2 = 1 - 0.999 ** t;
    g.forEach((L, l) =>
      L.forEach((r, j) =>
        r.forEach((gi, i) => {
          const m = (this.m[l][j][i] = 0.9 * this.m[l][j][i] + 0.1 * gi),
            v = (this.v[l][j][i] = 0.999 * this.v[l][j][i] + 0.001 * gi * gi),
            d = (rate * (m / c1)) / (Math.sqrt(v / c2) + 1e-8);
          if (i < this.w[l][j].length) this.w[l][j][i] -= d;
          else this.b[l][j] -= d;
        }),
      ),
    );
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
/** Two-class point sets inside the square from -1 to 1. */
export const DATASETS = {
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
