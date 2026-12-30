// Trains several designs from several random starts and compares them. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { CHOICES, DEFAULTS, OWN, clean, sizesOf, summary } from './lab.js';
import { Network } from './network.js';
import { $, NAMES, download, el, options, percent } from './page.js';

const COLUMNS = ['layers', 'width', 'act', 'optimiser', 'rate', 'l2', 'inputs'],
  SETS = { 'x, y': ['x', 'y'], 'x, y and squares': ['x', 'y', 'x squared', 'y squared'], 'x, y and sines': ['x', 'y', 'sine of x', 'sine of y'] };
let designs = [
    { layers: 0, width: 2 },
    { layers: 1, width: 4 },
    { layers: 2, width: 8 },
    { layers: 2, width: 8, act: 'relu' },
  ].map((d) => clean({ ...DEFAULTS, ...d })),
  found = [],
  worker = null;

options($('c-data'), CHOICES.data.filter((d) => d !== OWN));
$('c-data').value = 'Spirals';
const parameters = (d) => new Network(sizesOf(d), d.act, () => 0.5).parameters;
const words = (d) => (d.layers ? `${d.layers} × ${d.width} ${NAMES[d.act]}` : 'No hidden layer');

function table() {
  $('designs').replaceChildren(
    ...designs.map((d, i) => {
      const cell = (name) => {
        const select = el('select', { ariaLabel: `${name} of design ${i + 1}`, disabled: !!worker || (d.layers === 0 && ['width', 'act'].includes(name)) });
        if (name === 'inputs') {
          options(select, Object.keys(SETS));
          select.value = Object.keys(SETS).find((k) => SETS[k].join() === d.inputs.join()) ?? 'x, y';
        } else {
          options(select, CHOICES[name]);
          select.value = d[name];
        }
        select.onchange = () => {
          designs[i] = clean({ ...d, [name]: name === 'inputs' ? SETS[select.value] : select.value });
          forget();
        };
        return el('td', {}, select);
      };
      const remove = el('button', { type: 'button', className: 'plain', textContent: 'Remove', ariaLabel: `Remove design ${i + 1}`, disabled: !!worker || designs.length < 2 });
      remove.onclick = () => {
        designs.splice(i, 1);
        forget();
      };
      return el('tr', {}, el('th', { textContent: i + 1, scope: 'row' }), ...COLUMNS.map(cell), el('td', { className: 'num', textContent: parameters(d) }), el('td', {}, remove));
    }),
  );
  $('add').disabled = !!worker || designs.length >= 6;
}
function forget() {
  found = [];
  table();
  results();
}
function results() {
  const done = found.flat().length,
    wanted = designs.length * +$('seeds').value;
  $('c-csv').hidden = !done || !!worker;
  $('compared').hidden = !done;
  if (!done) return;
  const lists = designs.map((_, i) => found[i] ?? []),
    lowest = Math.min(0.5, ...lists.flat().map((t) => t.accuracy)),
    x = (v) => 6 + ((v - lowest) / (1 - lowest)) * 288;
  $('c-rows').replaceChildren(
    ...lists.map((list, i) => {
      if (!list.length) return el('tr', {}, el('th', { textContent: `${i + 1}. ${words(designs[i])}` }), el('td', { textContent: 'Waiting', colSpan: 5 }));
      const s = summary(list),
        plot = el('td');
      plot.innerHTML = `<svg viewBox="0 0 300 28" role="img" aria-label="Each run: ${list.map((t) => percent(t.accuracy)).join(', ')}"><path d="M6 14H294"/>${list.map((t) => `<circle cx="${x(t.accuracy)}" cy="14" r="4.5"/>`).join('')}<path class="mean" d="M${x(s.mean)} 3V25"/></svg>`;
      return el(
        'tr',
        {},
        el('th', { textContent: `${i + 1}. ${words(designs[i])}`, scope: 'row' }),
        plot,
        ...[percent(s.mean, 1), `${percent(s.low, 1)} to ${percent(s.high, 1)}`, s.loss.toFixed(3), `${(s.gap * 100).toFixed(1)}`].map((textContent) => el('td', { textContent, className: 'num' })),
      );
    }),
  );
  $('scale').textContent = `Each dot is one random start, from ${percent(lowest)} on the left to 100% on the right. The upright line is the average.`;
  $('c-told').textContent = done < wanted ? `${done} of ${wanted} runs finished.` : `All ${wanted} runs finished. Differences smaller than the spread of the dots can be chance.`;
}
function stop() {
  worker?.terminate();
  worker = null;
  $('run').textContent = 'Compare';
  table();
  results();
}
$('run').onclick = () => {
  if (worker) return stop();
  const shared = { data: $('c-data').value, noise: $('c-noise').value };
  found = designs.map(() => []);
  worker = new Worker('src/worker.js', { type: 'module' });
  worker.onerror = () => {
    stop();
    $('c-told').textContent = 'This browser could not start the comparison.';
  };
  worker.onmessage = ({ data }) => {
    if (data.done) return stop();
    found[data.design].push(data.result);
    results();
  };
  worker.postMessage({ designs: designs.map((d) => clean({ ...d, ...shared })), seeds: +$('seeds').value, steps: +$('c-steps').value });
  $('run').textContent = 'Stop';
  $('c-told').textContent = 'The first run has started.';
  table();
};
$('add').onclick = () => {
  designs.push(clean(designs.at(-1)));
  forget();
};
options($('c-noise'), CHOICES.noise);
$('c-noise').value = 0.1;
for (const id of ['c-data', 'c-noise', 'seeds', 'c-steps'])
  $(id).onchange = () => {
    if (worker) stop();
    forget();
    $('c-told').textContent = '';
  };
$('c-csv').onclick = () => {
  const head = ['design', ...COLUMNS, 'pattern', 'noise', 'updates', 'start', 'right_on_unseen', 'loss_on_unseen', 'right_on_training'],
    rows = found.flatMap((list, i) =>
      list.map((t, k) => [i + 1, ...COLUMNS.map((c) => (c === 'inputs' ? designs[i].inputs.join(' + ') : designs[i][c])), $('c-data').value, $('c-noise').value, $('c-steps').value, k + 1, t.accuracy, t.loss, t.trainAccuracy]),
    );
  download('comparison.csv', [head, ...rows].map((r) => r.join(',')).join('\n') + '\n', 'text/csv');
};
table();
results();
