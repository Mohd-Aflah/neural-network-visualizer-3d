// One attention head that learns to look things up, written from scratch. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
export const LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
export const NUMBERS = 8;
export const SLOTS = 5;
const SIZE = 8; // length of each question and label vector

const softmax = (scores) => {
  const top = Math.max(...scores);
  const powers = scores.map((s) => Math.exp(s - top));
  const total = powers.reduce((t, p) => t + p, 0);
  return powers.map((p) => p / total);
};
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);

/** A row of different letters, each with a number, and one of those letters to ask about. */
export function makeRow(random) {
  const pool = LETTERS.map((_, i) => i);
  const cards = Array.from({ length: SLOTS }, () => ({
    letter: pool.splice(Math.floor(random() * pool.length), 1)[0],
    number: Math.floor(random() * NUMBERS),
  }));
  return { cards, ask: Math.floor(random() * SLOTS) };
}

export class Attention {
  constructor(random) {
    const table = (rows, columns, size) =>
      Array.from({ length: rows }, () => Array.from({ length: columns }, () => (random() - 0.5) * size));
    this.weights = {
      question: table(LETTERS.length, SIZE, 0.6),
      label: table(LETTERS.length, SIZE, 0.6),
      content: table(NUMBERS, NUMBERS, 0.2),
    };
    const zeros = () =>
      Object.fromEntries(Object.entries(this.weights).map(([k, t]) => [k, t.map((r) => r.map(() => 0))]));
    this.zeros = zeros;
    this.first = zeros();
    this.second = zeros();
    this.step = 0;
  }
  /** How well the question about one letter matches the label of another. */
  match(asked, letter) {
    return dot(this.weights.question[asked], this.weights.label[letter]) / Math.sqrt(SIZE);
  }
  forward({ cards, ask }) {
    const asked = cards[ask].letter;
    const looks = softmax(cards.map((c) => this.match(asked, c.letter)));
    const mix = Array.from({ length: NUMBERS }, (_, n) =>
      cards.reduce((t, c, i) => t + looks[i] * this.weights.content[c.number][n], 0),
    );
    return { asked, looks, chances: softmax(mix) };
  }
  /** Average cross-entropy gradient over a batch of rows. */
  gradient(rows) {
    const g = this.zeros();
    const { question, label, content } = this.weights;
    for (const row of rows) {
      const { asked, looks, chances } = this.forward(row);
      const right = row.cards[row.ask].number;
      const error = chances.map((p, n) => (p - (n === right ? 1 : 0)) / rows.length);
      const pull = row.cards.map((c) => dot(error, content[c.number]));
      const average = dot(looks, pull);
      row.cards.forEach((c, i) => {
        for (let n = 0; n < NUMBERS; n++) g.content[c.number][n] += looks[i] * error[n];
        const slope = (looks[i] * (pull[i] - average)) / Math.sqrt(SIZE);
        for (let k = 0; k < SIZE; k++) {
          g.question[asked][k] += slope * label[c.letter][k];
          g.label[c.letter][k] += slope * question[asked][k];
        }
      });
    }
    return g;
  }
  /** One Adam update. */
  train(rows, rate) {
    const g = this.gradient(rows);
    const t = ++this.step;
    for (const [name, table] of Object.entries(this.weights))
      table.forEach((r, i) =>
        r.forEach((_, j) => {
          const m = (this.first[name][i][j] = 0.9 * this.first[name][i][j] + 0.1 * g[name][i][j]);
          const v = (this.second[name][i][j] = 0.999 * this.second[name][i][j] + 0.001 * g[name][i][j] ** 2);
          r[j] -= (rate * (m / (1 - 0.9 ** t))) / (Math.sqrt(v / (1 - 0.999 ** t)) + 1e-8);
        }),
      );
  }
  evaluate(rows) {
    let loss = 0;
    let right = 0;
    for (const row of rows) {
      const { chances } = this.forward(row);
      const wanted = row.cards[row.ask].number;
      loss -= Math.log(Math.max(chances[wanted], 1e-12));
      right += chances.indexOf(Math.max(...chances)) === wanted;
    }
    return { loss: loss / rows.length, accuracy: right / rows.length };
  }
}
