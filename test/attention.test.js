import test from 'node:test';
import assert from 'node:assert/strict';
import { Attention, LETTERS, NUMBERS, SLOTS, makeRow } from '../src/attention.js';
import { rng } from '../src/network.js';

const rows = (n, random) => Array.from({ length: n }, () => makeRow(random));

test('a row never repeats a letter, so each question has one answer', () => {
  for (const { cards } of rows(200, rng(1))) assert.equal(new Set(cards.map((c) => c.letter)).size, cards.length);
});
test('gradients match numerical ones', () => {
  const random = rng(5);
  const head = new Attention(random);
  const data = rows(6, random);
  const g = head.gradient(data);
  const h = 1e-5;
  for (const [name, table] of Object.entries(head.weights))
    table.forEach((row, i) =>
      row.forEach((value, j) => {
        row[j] = value + h;
        const up = head.evaluate(data).loss;
        row[j] = value - h;
        const down = head.evaluate(data).loss;
        row[j] = value;
        assert.ok(Math.abs((up - down) / 2 / h - g[name][i][j]) < 1e-7, `${name} ${i} ${j}`);
      }),
    );
});
test('it learns to look at the card with the asked letter', () => {
  const random = rng(8);
  const head = new Attention(random);
  const unseen = rows(400, rng(99));
  assert.ok(head.evaluate(unseen).accuracy < 0.35, 'it must not know the answer before training');
  for (let i = 0; i < 600; i++) head.train(rows(16, random), 0.03);
  assert.ok(head.evaluate(unseen).accuracy > 0.97);
  for (const row of unseen.slice(0, 50)) {
    const { looks } = head.forward(row);
    assert.equal(looks.indexOf(Math.max(...looks)), row.ask);
  }
  LETTERS.forEach((_, asked) => {
    const scores = LETTERS.map((__, letter) => head.match(asked, letter));
    assert.equal(scores.indexOf(Math.max(...scores)), asked);
  });
});
test('a head that knows nothing looks at all cards equally, with a loss of ln 8', () => {
  const head = new Attention(rng(1));
  for (const table of Object.values(head.weights)) for (const row of table) row.fill(0);
  const random = rng(2),
    data = rows(50, random),
    { looks, chances } = head.forward(data[0]);
  assert.deepEqual(looks, new Array(SLOTS).fill(1 / SLOTS));
  assert.deepEqual(chances, new Array(NUMBERS).fill(1 / NUMBERS));
  assert.ok(Math.abs(head.evaluate(data).loss - Math.log(NUMBERS)) < 1e-12);
});
test('a head built by hand, which looks only at the asked letter and reads its number, answers every row', () => {
  const head = new Attention(rng(1)),
    { question, label, content } = head.weights;
  LETTERS.forEach((_, i) => {
    question[i].fill(0);
    label[i].fill(0);
    question[i][i] = label[i][i] = 20;
  });
  content.forEach((row, n) => {
    row.fill(0);
    row[n] = 30;
  });
  assert.ok(Math.abs(head.match(2, 2) - 400 / Math.sqrt(8)) < 1e-9); // the dot product, divided by the root of the length
  assert.equal(head.match(2, 3), 0);
  const result = head.evaluate(rows(200, rng(3)));
  assert.equal(result.accuracy, 1);
  assert.ok(result.loss < 1e-9);
});
