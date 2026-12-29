# Neural Network Visualizer 3D: documentation

## Files

| File | Purpose |
|---|---|
| `src/network.js` | Network, backpropagation, Adam, point patterns |
| `src/main.js` | 3D scene and controls |
| `src/attention.js` | The attention head and its training |
| `src/attention-view.js` | The attention page |
| `src/style.css`, `src/attention.css` | Styles |
| `test/` | Tests |
| `vendor/` | Three.js |

## Reading the picture

- **Lines** are weights. Pink is positive, teal is negative, thicker is stronger.
- **Balls** are neurons, coloured by their output for one training point. The point changes about once a second.
- **Landscape** is the network's answer at each spot on the board. High and pink means it expects a pink point.

## Using the network in code

```js
import { Network } from './src/network.js';
const net = new Network([2, 8, 8, 1], 'tanh');
net.train([{ x: [0.2, 0.4], y: 1 }], 0.01);
net.predict([0.2, 0.4]);
```

## Things to try

1. Set 1 layer with 2 neurons on rings. It cannot close the circle.
2. Raise the learning rate to 0.1 and watch the loss jump about.
3. Raise the noise and see accuracy hit a ceiling.

## The attention page

`src/attention.js` holds one attention head with three tables of weights: a question vector and a label vector for each letter, and an output table for each number. A row shows five different letters, each with a number, and one letter is asked about. The match between a question and a label is their dot product, divided by the square root of the vector length. Softmax turns the matches into shares that add up to 100%, and the answer is the average of the outputs weighted by those shares.

It trains on new random rows with Adam, 16 rows per update. The gradients are worked out by hand and tested against numerical ones. In the tests, 600 updates take it from below 35% to above 97% right on 400 unseen rows. This is a teaching example: a language model has many heads, learns longer vectors and also uses the order of words.

## Support

support@aflah.xyz

Copyright © 2026 Mohammed Aflah
