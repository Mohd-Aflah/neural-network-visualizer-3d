// Small helpers that all views share. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
export const $ = (id) => document.getElementById(id);
export const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const percent = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const viewing = (name) => document.documentElement.dataset.view === name;
export const NAMES = {
  tanh: 'Tanh',
  relu: 'ReLU',
  adam: 'Adam',
  momentum: 'Momentum',
  sgd: 'Plain descent',
};
export const options = (select, values, label = (v) => NAMES[v] ?? v) =>
  select.replaceChildren(...values.map((v) => el('option', { value: v, textContent: label(v) })));
export function download(name, text, type) {
  const link = el('a', { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
/** Makes a canvas as sharp as the screen and returns its context, or null while it is hidden. */
export function sharp(canvas) {
  const { width, height } = canvas.getBoundingClientRect(),
    k = Math.min(devicePixelRatio, 2);
  if (!width) return null;
  if (canvas.width !== Math.round(width * k) || canvas.height !== Math.round(height * k)) {
    canvas.width = Math.round(width * k);
    canvas.height = Math.round(height * k);
  }
  const g = canvas.getContext('2d');
  g.setTransform(k, 0, 0, k, 0, 0);
  g.clearRect(0, 0, width, height);
  return { g, width, height };
}
