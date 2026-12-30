// Runs a comparison away from the page, so that the page stays quick. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { trial } from './lab.js';
onmessage = ({ data: { designs, seeds, steps } }) => {
  for (let seed = 1; seed <= seeds; seed++)
    designs.forEach((settings, design) => {
      postMessage({ design, seed, result: trial({ ...settings, seed }, steps) });
    });
  postMessage({ done: true });
};
