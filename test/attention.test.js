import test from 'node:test';
import assert from 'node:assert/strict';
import { Attention, LETTERS, makeRow } from '../src/attention.js';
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
