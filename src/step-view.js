// One update of a very small network, with every number written out. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Network, rng } from './network.js';
import { $, el } from './page.js';

const f = (v, digits = 3) => (Math.abs(v) < 5e-7 ? 0 : v).toFixed(digits).replace('-', '\u2212'),
  NEURONS = ['Hidden 1', 'Hidden 2', 'Answer'],
  RATE = 0.5;
let net,
  seed = 4;

/** Loss of one point: the smaller, the surer the network is of the right class. */
const lossOf = (point) => net.evaluate([point]).loss;
const point = () => ({ x: [+$('px').value, +$('py').value], y: +$('target').value });

/** The slope of the loss, found by moving one number a little both ways. */
function nudge(read, write, p) {
  const h = 1e-5,
    old = read();
  write(old + h);
  const up = lossOf(p);
  write(old - h);
  const down = lossOf(p);
  write(old);
  return (up - down) / 2 / h;
}
function make() {
  net = new Network([2, 2, 1], 'tanh', rng(seed));
  net.b = [
    [0.1, -0.2],
    [0.05],
  ];
  draw();
}
function draw() {
  const p = point(),
    [input, hidden, [answer]] = net.forward(p.x),
    g = net.gradient([p]),
    sum = (l, j, from) => net.w[l][j].reduce((t, w, i) => t + w * from[i], net.b[l][j]),
    written = (l, j, from) =>
      `${net.w[l][j].map((w, i) => `${f(w)} × ${f(from[i])}`).join(' + ')} + ${f(net.b[l][j])} = ${f(sum(l, j, from))}`;
  $('px-now').textContent = f(p.x[0], 2);
  $('py-now').textContent = f(p.x[1], 2);
  $('forward').replaceChildren(
    ...[
      [NEURONS[0], written(0, 0, input), `tanh = ${f(hidden[0])}`],
      [NEURONS[1], written(0, 1, input), `tanh = ${f(hidden[1])}`],
      [NEURONS[2], written(1, 0, hidden), `sigmoid = ${f(answer)}`],
    ].map(([name, a, b]) => el('tr', {}, el('th', { textContent: name }), el('td', { textContent: a }), el('td', { textContent: b }))),
  );
  $('error').textContent = `The answer should be ${p.y}. It is ${f(answer)}, so the loss is ${f(lossOf(p))}. The slope at the answer is ${f(answer)} \u2212 ${p.y} = ${f(answer - p.y)}. Everything below follows from this number.`;
  const rows = [];
  net.w.forEach((L, l) =>
    L.forEach((row, j) => {
      const names = [...row.map((_, i) => (l ? `Hidden ${i + 1}` : ['x', 'y'][i])), 'bias'];
      names.forEach((from, i) => {
        const isWeight = i < row.length,
          read = () => (isWeight ? row[i] : net.b[l][j]),
          write = (v) => (isWeight ? (row[i] = v) : (net.b[l][j] = v)),
          slope = g[l][j][i];
        rows.push(
          el(
            'tr',
            {},
            el('th', { textContent: `${from} to ${NEURONS[l ? 2 : j].toLowerCase()}` }),
            ...[f(read()), f(slope, 5), f(nudge(read, write, p), 5), f(read() - RATE * slope)].map((textContent) => el('td', { textContent, className: 'num' })),
          ),
        );
      });
    }),
  );
  $('slopes').replaceChildren(...rows);
  drawNet(input, hidden, answer);
}
function drawNet(input, hidden, answer) {
  const at = { in: [[70, 60], [70, 190]], hid: [[270, 60], [270, 190]], out: [[470, 125]] },
    line = ([x1, y1], [x2, y2], w, t) =>
      `<path d="M${x1} ${y1}L${x2} ${y2}" class="${w > 0 ? 'one' : 'zero'}" stroke-width="${1 + Math.min(7, Math.abs(w) * 3)}"/><text x="${x1 + (x2 - x1) * t}" y="${y1 + (y2 - y1) * t - 6}" class="tag">${f(w, 2)}</text>`,
    ball = ([x, y], name, v) => `<circle cx="${x}" cy="${y}" r="27"/><text x="${x}" y="${y + 5}">${f(v, 2)}</text><text x="${x}" y="${y + 46}" class="name">${name}</text>`;
  $('small-net').innerHTML =
    at.in.flatMap((a, i) => at.hid.map((b, j) => line(a, b, net.w[0][j][i], i === j ? 0.5 : 0.3))).join('') +
    at.hid.map((a, i) => line(a, at.out[0], net.w[1][0][i], 0.5)).join('') +
    at.in.map((a, i) => ball(a, 'xy'[i], input[i])).join('') +
    at.hid.map((a, i) => ball(a, NEURONS[i], hidden[i])).join('') +
    ball(at.out[0], 'Answer', answer);
}
for (const id of ['px', 'py', 'target']) $(id).oninput = draw;
$('take').onclick = () => {
  const before = lossOf(point());
  net.train([point()], RATE, { optimiser: 'sgd' });
  draw();
  $('after').textContent = `Update ${net.step}: the loss went from ${f(before)} to ${f(lossOf(point()))}.`;
};
$('take-new').onclick = () => {
  seed++;
  $('after').textContent = '';
  make();
};
make();
