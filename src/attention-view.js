// The attention page. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Attention, LETTERS, makeRow } from './attention.js';
import { rng } from './network.js';

const $ = (id) => document.getElementById(id);
const el = (tag, text = '', className = '') =>
  Object.assign(document.createElement(tag), { textContent: text, className });
const RATE = 0.01;
const BATCH = 16;
const STEP_TIME = 60; // milliseconds between updates, slow enough to follow
const FINISHED = 1500;

let seed = 1;
let random, head, unseen, row, playing, last;

function reset() {
  random = rng(seed++);
  head = new Attention(random);
  unseen = Array.from({ length: 300 }, () => makeRow(random));
  newCards();
  play(true);
}
function newCards() {
  row = makeRow(random);
  $('cards').replaceChildren(
    ...row.cards.map((card, i) => {
      const button = el('button', '', 'card');
      button.type = 'button';
      button.append(el('b', LETTERS[card.letter]), el('span', card.number), el('small'));
      button.setAttribute('aria-label', `Ask about ${LETTERS[card.letter]}, which has ${card.number}`);
      button.onclick = () => {
        row = { ...row, ask: i };
        draw();
      };
      return button;
    }),
  );
  draw();
}
function play(on) {
  playing = on;
  $('a-play').textContent = on ? 'Pause' : 'Train';
}
const percent = (v) => `${Math.round(v * 100)}%`;

function draw() {
  const { asked, looks, chances } = head.forward(row);
  const guess = chances.indexOf(Math.max(...chances));
  const cards = [...$('cards').children];
  const box = $('lines').getBoundingClientRect();
  cards.forEach((card, i) => {
    card.lastChild.textContent = percent(looks[i]);
    card.setAttribute('aria-pressed', i === row.ask);
  });
  $('lines').setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
  $('lines').innerHTML = cards
    .map((card, i) => {
      const side = card.getBoundingClientRect();
      const x = side.left + side.width / 2 - box.left;
      const [middle, bottom] = [box.width / 2, box.height];
      const curve = `M${middle} ${bottom}C${middle} ${bottom / 2} ${x} ${bottom / 2} ${x} 0`;
      return `<path d="${curve}" stroke-width="${1 + looks[i] * 22}" opacity="${0.25 + looks[i] * 0.75}"/>`;
    })
    .join('');
  $('question').textContent = `Which number is under ${LETTERS[asked]}?`;
  const right = guess === row.cards[row.ask].number;
  $('answer').textContent = `Its answer: ${guess}, ${right ? 'right' : 'wrong'} (${percent(chances[guess])} sure)`;
  drawGrid(asked);
}
function drawGrid(asked) {
  const test = head.evaluate(unseen);
  $('a-score').textContent =
    `${percent(test.accuracy)} right on ${unseen.length} rows it never trained on, after ${head.step} updates.`;
  $('grid').replaceChildren(
    ...LETTERS.map((letter, i) => {
      const line = el('tr', '', i === asked ? 'on' : '');
      line.append(
        el('th', letter),
        ...LETTERS.map((_, j) => {
          const score = head.match(i, j);
          const cell = el('td', score.toFixed(1));
          const strength = Math.min(1, Math.abs(score) / 4);
          cell.style.background = `color-mix(in srgb, var(--${score > 0 ? 'one' : 'zero'}) ${Math.round(strength * 45)}%, var(--surface))`;
          return cell;
        }),
      );
      return line;
    }),
  );
}
function frame(now) {
  if (playing && document.documentElement.dataset.view === 'attention' && now - (last ?? 0) > STEP_TIME) {
    last = now;
    const steps = matchMedia('(prefers-reduced-motion: reduce)').matches ? 50 : 3;
    for (let i = 0; i < steps; i++)
      head.train(
        Array.from({ length: BATCH }, () => makeRow(random)),
        RATE,
      );
    if (head.step >= FINISHED) play(false);
    draw();
  }
  requestAnimationFrame(frame);
}
$('letters').append(...LETTERS.map((letter) => el('th', letter)));
$('a-play').onclick = () => play(!playing);
$('a-next').onclick = newCards;
$('a-reset').onclick = reset;
addEventListener('resize', draw);
addEventListener('themechange', draw);
reset();
requestAnimationFrame(frame);
