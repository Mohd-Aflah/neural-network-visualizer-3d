# Neural Network Visualizer 3D

Train a real neural network in your browser and see everything it does: every weight, every neuron and the landscape of its answers, in 3D. Then work through one update number by number, compare designs fairly, and watch attention learn.

![The network and its landscape while it learns](docs/pictures/train.png)

**Live:** https://neural.aflah.xyz/ · **Documentation:** https://neural.aflah.xyz/documentation/ · **Paper:** [docs/PAPER.md](docs/PAPER.md)

| One update, number by number | Designs compared from several random starts | An attention head learning where to look |
|---|---|---|
| ![One update, number by number](docs/pictures/update.png) | ![Designs compared from several random starts](docs/pictures/compare.png) | ![An attention head learning where to look](docs/pictures/attention.png) |

## Features

- Real training with backpropagation, written from scratch without a library
- Six patterns to learn, or your own points drawn on the board
- Three optimisers, two activations, weight decay, batch size, and seven inputs such as squares and sines
- Press a neuron to see its weights and the landscape of what it has learned
- Loss on training points beside loss on 400 points the network never trains on
- One update worked out in full, with each slope checked against a measured one
- A comparison of up to six designs from several random starts, as a chart and a CSV file
- One attention head, the core of language models, learning where to look
- Save and open networks, copy a link to an experiment, save a picture
- Light and dark theme, touch, keyboard, no account and no server

## What was measured

960 training runs of eight designs on six patterns, 20 random starts each:

- When two designs differed by 2 to 5 points on average, a single run named the wrong one in 18% of cases and showed no difference in 26%
- One layer of 12 neurons was as good as larger networks on every pattern except spirals, within half a point
- An attention head learned its lookup task to 100% in 100 updates, and reached 39% when it could not choose where to look

Tables, method and limits are in the [research paper](docs/PAPER.md).

## Run it

It is a static site, so any web server works:

```bash
npx serve .
```

Then open the address it prints. Nothing is loaded from other sites, and nothing costs money.

## Test it

```bash
npm test
```

The tests compare every backpropagated gradient with a numerical one, check that the network learns the patterns well enough to classify unseen points, and check saved files, links, optimisers and the attention head.

`npm run compare` repeats the experiment of the paper on your computer and writes `research/results.json`. It takes about 12 minutes on a laptop.

## How it works

![Architecture of Neural Network Visualizer 3D](docs/architecture.svg)

`src/network.js` is the network itself and has no dependencies. For each picture the page runs a few updates, then `src/scene.js` redraws the weights, neurons and landscape with Three.js. Comparisons run in a separate thread, so the page stays quick.

## Limits

- Built for learning, not for real workloads: networks have at most 3 hidden layers of 12 neurons and two classes of points
- Small networks often fail on spirals. That is expected, and worth trying
- The attention page shows a single head on a made-up task. A language model has many heads and layers
- Your own points have no unseen points beside them, so their score is only for the points you drew

## Documentation

| Page | What it answers |
|---|---|
| [Overview](https://neural.aflah.xyz/documentation/overview/) | What you can do here and how it works. |
| [Using it](https://neural.aflah.xyz/documentation/guide/) | What the picture shows, and experiments worth trying. |
| [The mathematics](https://neural.aflah.xyz/documentation/mathematics/) | The formulas behind the learning, as the code uses them. |
| [Comparing designs](https://neural.aflah.xyz/documentation/comparing/) | Why one training run proves little, and what the comparison measures. |
| [Research paper](https://neural.aflah.xyz/documentation/paper/) | One training run is not enough: small networks compared from many random starts. |
| [Run it and use the code](https://neural.aflah.xyz/documentation/code/) | Start it on your computer, test it and use the network in your own program. |
| [Limits](https://neural.aflah.xyz/documentation/limits/) | What this is not, and who made what. |

The pages are built from this file and [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) by `node site/build.mjs`, and the tests fail when they are out of date.

## Credits

- Typefaces: see `kit/FONTS.md`. Icons: [Phosphor](https://phosphoricons.com), MIT Licence
- 3D rendering: [Three.js](https://threejs.org), MIT Licence (`vendor/THREE-LICENSE`)

## Support

Questions or bugs: [support@aflah.xyz](mailto:support@aflah.xyz)

## Licence and copyright

Copyright © 2026 Mohammed Aflah ([aflah.xyz](https://aflah.xyz)). Released under the [MIT Licence](LICENSE). Third-party parts keep their own licences.
