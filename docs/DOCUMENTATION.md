# Neural Network Visualizer 3D: documentation

## Files

| File | Purpose |
|---|---|
| `src/network.js` | Network, backpropagation, Adam, point patterns |
| `src/main.js` | 3D scene and controls |
| `src/style.css` | Styles |
| `test/network.test.js` | Tests |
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

## Support

support@aflah.xyz

Copyright © 2026 Mohammed Aflah
