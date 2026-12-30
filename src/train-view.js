// The view in which a network learns. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { CHOICES, OWN, asInputs, begin, clean, fromQuery, open, save, toQuery, update } from './lab.js';
import { INPUTS, see } from './network.js';
import { $, css, download, el, options, percent, sharp, viewing } from './page.js';
import { makeScene } from './scene.js';

const SELECTS = ['data', 'layers', 'width', 'act', 'optimiser', 'rate', 'l2', 'batch', 'noise'],
  calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
let settings = fromQuery(location.search),
  own = [],
  run,
  playing = !calm,
  history = [],
  chosen = null,
  probe = 0,
  scene = null,
  flat;

for (const name of SELECTS) options($(name), CHOICES[name]);
$('inputs').append(
  ...Object.keys(INPUTS).map((name) =>
    el('label', { className: 'tick' }, el('input', { type: 'checkbox', value: name, name: 'input' }), name),
  ),
);
const ticks = [...document.querySelectorAll('[name=input]')];

function show() {
  for (const name of SELECTS) $(name).value = settings[name];
  $('seed').value = settings.seed;
  for (const t of ticks) t.checked = settings.inputs.includes(t.value);
  $('width').disabled = settings.layers === 0;
  $('noise').disabled = $('fresh').disabled = settings.data === OWN;
  $('own').hidden = settings.data !== OWN;
  const query = toQuery(settings);
  window.history.replaceState(null, '', `${location.pathname}${query ? '?' + query : ''}${location.hash}`);
}
function restart(net) {
  run = begin(settings, own);
  if (net) run.net = net;
  history = [];
  chosen = null;
  $('told').textContent = '';
  scene?.build(run.net);
  show();
  measure();
  draw();
}
const play = (on) => {
  playing = on;
  $('play').textContent = on ? 'Pause' : 'Train';
};
/** The value drawn as a landscape: the answer of the network, or the output of the chosen neuron. */
function value(a, b) {
  const out = run.net.forward(see([a, b], settings.inputs));
  if (!chosen) return out.at(-1)[0];
  const v = out[chosen.layer][chosen.index];
  return chosen.layer === out.length - 1 ? v : Math.max(0, Math.min(1, v / 2 + 0.5));
}
function measure() {
  const { net, train, test } = run,
    seen = train.length ? net.evaluate(train) : null,
    unseen = test.length ? net.evaluate(test) : null;
  if (seen && history.at(-1)?.step !== net.step) history.push({ step: net.step, seen: seen.loss, unseen: unseen?.loss });
  if (history.length > 400) history = history.filter((_, i) => i % 2 === 0 || i === history.length - 1);
  $('acc').textContent = unseen ? percent(unseen.accuracy, 1) : 'None';
  $('acc-train').textContent = seen ? percent(seen.accuracy, 1) : 'None';
  $('loss').textContent = (unseen ?? seen)?.loss.toFixed(3) ?? 'None';
  $('step').textContent = net.step.toLocaleString('en');
  $('params').textContent = net.parameters;
}
function draw() {
  const { net, train, points } = run;
  scene?.draw(net, train.length ? net.forward(train[probe % train.length].x) : null, points, value, chosen);
  drawBoard();
  drawCurve();
  drawNeuron();
}
function drawBoard() {
  const at = sharp($('board'));
  if (!at) return;
  const { g, width } = at,
    n = 48,
    [one, zero, middle, ink] = ['--one', '--zero', '--middle', '--ink'].map(css),
    small = (flat ??= Object.assign(document.createElement('canvas'), { width: n, height: n })).getContext('2d');
  small.globalAlpha = 1;
  small.fillStyle = middle;
  small.fillRect(0, 0, n, n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const p = value(((i + 0.5) / n) * 2 - 1, 1 - ((j + 0.5) / n) * 2);
      small.globalAlpha = Math.min(0.72, Math.abs(p - 0.5) * 1.3);
      small.fillStyle = p > 0.5 ? one : zero;
      small.fillRect(i, j, 1, 1);
    }
  g.drawImage(flat, 0, 0, width, width); // drawn small and enlarged, so that the colours run into each other
  g.globalAlpha = 1;
  g.lineWidth = 1.2;
  for (const { x, y } of $('hidden-points').checked ? run.unseen : run.points) {
    const [a, b] = [((x[0] + 1) / 2) * width, ((1 - x[1]) / 2) * width];
    g.beginPath();
    if (y) g.arc(a, b, 3.6, 0, 7);
    else g.rect(a - 3.2, b - 3.2, 6.4, 6.4);
    g.fillStyle = y ? one : zero;
    g.fill();
    g.strokeStyle = ink;
    g.stroke();
  }
}
function drawCurve() {
  const at = sharp($('curve'));
  if (!at) return;
  const { g, width, height } = at,
    [left, right, top, bottom] = [38, 74, 10, 24],
    end = Math.max(1, run.net.step),
    most = Math.max(0.7, ...history.flatMap((h) => [h.seen, h.unseen ?? 0])),
    px = (s) => left + (s / end) * (width - left - right),
    py = (v) => top + (1 - v / most) * (height - top - bottom);
  g.font = `12px ${css('--sans')}`;
  g.fillStyle = css('--soft');
  g.strokeStyle = css('--line');
  g.lineWidth = 1;
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (const v of [0, most / 2, most]) {
    g.beginPath();
    g.moveTo(left, py(v));
    g.lineTo(width - right, py(v));
    g.stroke();
    g.fillText(v.toFixed(2), left - 6, py(v));
  }
  g.textBaseline = 'alphabetic';
  g.fillText(`${end.toLocaleString('en')} updates`, width - right, height - 5);
  const ends = [];
  for (const [key, colour, name, dash] of [
    ['seen', '--soft', 'Training', [5, 4]],
    ['unseen', '--ink', 'Unseen', []],
  ]) {
    if (history.at(-1)?.[key] === undefined) continue;
    g.strokeStyle = css(colour);
    g.lineWidth = 2;
    g.setLineDash(dash);
    g.beginPath();
    for (const h of history) g.lineTo(px(h.step), py(h[key]));
    g.stroke();
    g.setLineDash([]);
    ends.push({ y: py(history.at(-1)[key]), name, colour });
  }
  if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 15) {
    const [up, low] = ends[0].y <= ends[1].y ? ends : [ends[1], ends[0]],
      middle = Math.min((up.y + low.y) / 2, height - bottom - 8);
    up.y = middle - 8;
    low.y = middle + 8;
  }
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  for (const e of ends) {
    g.fillStyle = css(e.colour);
    g.fillText(e.name, width - right + 8, e.y);
  }
}
const nameOf = (layer, index) =>
  layer === 0
    ? settings.inputs[index]
    : layer === run.net.sizes.length - 1
      ? 'answer'
      : `layer ${layer}, neuron ${index + 1}`;
function drawNeuron() {
  $('all').hidden = !chosen;
  $('land').textContent = chosen
    ? `The landscape shows the output of ${nameOf(chosen.layer, chosen.index)}.`
    : 'The landscape shows the answer of the whole network.';
  if (!chosen) return $('neuron').replaceChildren(el('p', { className: 'quiet', textContent: 'Press a ball in the picture to see its weights and what it has learned.' }));
  const { layer, index } = chosen,
    title = el('h3', { textContent: nameOf(layer, index)[0].toUpperCase() + nameOf(layer, index).slice(1) });
  if (layer === 0) return $('neuron').replaceChildren(title, el('p', { textContent: 'An input. It passes its value on and has no weights of its own.' }));
  const row = run.net.w[layer - 1][index],
    most = Math.max(...row.map(Math.abs), 1e-9);
  $('neuron').replaceChildren(
    title,
    el(
      'table',
      {},
      el('thead', {}, el('tr', {}, el('th', { textContent: 'From' }), el('th', { textContent: 'Weight', className: 'num' }), el('th'))),
      el(
        'tbody',
        {},
        ...row.map((w, i) => {
          const bar = el('i', { className: w > 0 ? 'one' : 'zero' });
          bar.style.width = `${(Math.abs(w) / most) * 100}%`;
          return el('tr', {}, el('th', { textContent: nameOf(layer - 1, i) }), el('td', { textContent: w.toFixed(2), className: 'num' }), el('td', { className: 'bar' }, bar));
        }),
        el('tr', {}, el('th', { textContent: 'Bias' }), el('td', { textContent: run.net.b[layer - 1][index].toFixed(2), className: 'num' }), el('td')),
      ),
    ),
  );
}

try {
  scene = makeScene($('view'), {
    onNeuron(found) {
      chosen = found;
      draw();
    },
  });
} catch {
  $('view').hidden = true;
  $('flat').hidden = false;
}

for (const name of SELECTS)
  $(name).onchange = (e) => {
    settings = clean({ ...settings, [name]: e.target.value });
    // These change how it learns, not what it is, so training goes on.
    if (['optimiser', 'rate', 'l2', 'batch'].includes(name)) return show();
    restart();
  };
for (const t of ticks)
  t.onchange = () => {
    const inputs = ticks.filter((x) => x.checked).map((x) => x.value);
    if (!inputs.length) {
      t.checked = true;
      return;
    }
    settings = clean({ ...settings, inputs });
    restart();
  };
$('seed').onchange = (e) => {
  settings = clean({ ...settings, seed: e.target.value });
  restart();
};
$('fresh').onclick = () => {
  settings = clean({ ...settings, seed: (settings.seed + 1) % 1000000 });
  restart();
};
$('play').onclick = () => play(!playing);
$('once').onclick = () => {
  play(false);
  if (run.train.length) update(run, settings);
  measure();
  draw();
};
$('reset').onclick = () => restart();
$('all').onclick = () => {
  chosen = null;
  draw();
};
$('home').onclick = () => scene?.home();
$('hidden-points').onchange = draw;
$('board').onclick = (e) => {
  if (settings.data !== OWN) return;
  const box = $('board').getBoundingClientRect(),
    x = [((e.clientX - box.x) / box.width) * 2 - 1, 1 - ((e.clientY - box.y) / box.height) * 2];
  if (own.length >= 400) return void ($('told').textContent = 'There is room for 400 points.');
  own.push({ x, y: +document.querySelector('[name=kind]:checked').value });
  run.train = asInputs(own, settings);
  measure();
  draw();
};
$('clear').onclick = () => {
  own = [];
  restart();
};
$('undo').onclick = () => {
  own.pop();
  run.train = asInputs(own, settings);
  measure();
  draw();
};
$('save').onclick = () => download('network.json', save(run.net, settings), 'application/json');
$('open').onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  try {
    if (file.size > 1e6) throw new Error('This file is too large for a saved network.');
    const saved = open(await file.text());
    settings = saved.settings;
    play(false);
    restart(saved.net);
    $('told').textContent = `Opened ${file.name}. Training is paused.`;
  } catch (error) {
    $('told').textContent = error.message;
  }
};
$('share').onclick = async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    $('told').textContent = 'Link copied. It opens the same settings and the same start.';
  } catch {
    $('told').textContent = 'Copy the address of this page. It holds all settings.';
  }
};
$('picture').onclick = () => {
  scene?.render();
  $('view').toBlob((blob) => blob && download('network.png', blob, 'image/png'));
};
addEventListener('themechange', () => {
  scene?.paint();
  if (run) draw();
});
addEventListener('resize', () => run && draw());

play(playing);
restart();
let last = 0,
  probeAt = 0;
(function frame(t) {
  requestAnimationFrame(frame);
  if (!viewing('train') || document.hidden) return;
  if (playing && t - last > 50 && run.train.length) {
    last = t;
    const end = performance.now() + 9,
      count = +$('speed').value;
    for (let i = 0; i < count && performance.now() < end; i++) update(run, settings);
    if (t - probeAt > 900) {
      probeAt = t;
      probe++;
    }
    measure();
    draw();
  }
  scene?.render();
})(0);
