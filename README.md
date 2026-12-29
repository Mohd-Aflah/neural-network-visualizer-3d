# Neural Network Visualizer 3D

Watch a real neural network learn, live in your browser. Weights thicken and change colour, neurons light up, and the network's guess rises out of the board as a 3D landscape.

![Neural Network Visualizer 3D screenshot](docs/screenshot.png)

**Live demo:** https://mohd-aflah.github.io/neural-network-visualizer-3d/

## Features

- Real training with backpropagation and the Adam optimiser, written from scratch
- Four patterns to learn: rings, spirals, checkers and moons
- Change layers, neurons, activation, learning rate and noise
- Accuracy and loss measured on 400 points the network never trains on
- No machine learning library, no server, no account
- A second page that shows [attention](https://mohd-aflah.github.io/neural-network-visualizer-3d/attention.html), the core of language models, learning where to look

## Run it

It is a static site, so any web server works:

```bash
npx serve .
```

Then open the address it prints.

## Test it

```bash
npm test
```

The tests compare every backpropagated gradient with a numerical one, and check that the network learns all four patterns well enough to classify unseen points.

## How it works

`src/network.js` is the network itself and has no dependencies. Each animation frame runs a few training steps, then `src/main.js` redraws the weights, neurons and landscape with Three.js.

More detail is in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Limits

- Built for learning, not for real workloads: networks have at most 3 hidden layers of 12 neurons
- Small networks often fail on spirals. That is expected, and worth trying
- Every restart uses new random points and weights, so results vary

## Credits

- 3D rendering: [Three.js](https://threejs.org), MIT Licence (`vendor/THREE-LICENSE`)

## Support

Questions or bugs: [support@aflah.xyz](mailto:support@aflah.xyz)

## Licence and copyright

Copyright © 2026 Mohammed Aflah ([aflah.xyz](https://aflah.xyz)). Released under the [MIT Licence](LICENSE). Third-party parts keep their own licences.
