# Neural Network Visualizer 3D: documentation

## Files

| File | Purpose |
|---|---|
| `src/network.js` | The network: answers, gradients, optimisers, inputs, point patterns |
| `src/lab.js` | Settings, links, saved networks, single trials and their summary |
| `src/train-view.js` | The Train page |
| `src/scene.js` | The 3D picture |
| `src/step-view.js` | One update worked out |
| `src/compare-view.js`, `src/worker.js` | The comparison and the thread it runs in |
| `src/attention.js`, `src/attention-view.js` | The attention head and its page |
| `src/page.js`, `src/style.css` | Small helpers and styles |
| `research/compare.mjs`, `research/results.json` | The comparison in the paper and its results |
| `research/more.mjs`, `research/more.json` | One run against many, and the attention experiment |
| `docs/PAPER.md` | The research paper |
| `test/` | Tests |
| `site/`, `kit/` | Builds the documentation pages, and the look of the site |
| `vendor/` | Three.js |

## Reading the picture

- **Lines** are weights. The colour gives the sign, the thickness the size.
- **Balls** are neurons, coloured by their output for one training point. The point changes about once a second.
- **Landscape** is the answer at each spot of the board: high means "this should be 1", low means "this should be 0".
- **Points** stand on the landscape. On the flat board they also differ in shape: a circle should be 1, a square 0.

Press a ball and the landscape shows the output of that neuron alone. The panel beside it lists its weights. Neurons in the first layer can only draw one straight fold. Later layers combine these folds into curves and islands.

## Settings

| Setting | What it does |
|---|---|
| Pattern | Which points must be told apart |
| Hidden layers, Neurons | The size of the network. Without a hidden layer it can only draw a straight border |
| Activation | The bend in each neuron: tanh is smooth, ReLU has a corner |
| Optimiser | How the slopes become a step |
| Learning rate | The size of a step |
| Pull to zero (L2) | Keeps weights small, which can help on unseen points |
| Points per update | All 240 give steady steps, few give quick and shaky ones |
| Noise | How far points stray from their pattern |
| Random start | The number behind the points and first weights. The same number repeats the same experiment |

Optimiser, learning rate, L2 and points per update can change while the network trains. The others start over.

## Your own points

Choose "My own points" as the pattern, pick a class and press the board. The network trains on what you drew, up to 400 points. Undo takes the last point back.

## Things to try

1. Choose no hidden layer on rings: it fails. Then tick "x squared" and "y squared" and untick x and y: now it needs no hidden layer at all.
2. Raise the learning rate to 0.1 and watch the loss jump about.
3. Raise the noise and see the score on unseen points fall behind the score on training points.
4. Train 2 layers of 8 on spirals from several random starts. Some get stuck.
5. Compare plain descent with Adam in the Compare page.

## How a network answers

Each neuron adds up its inputs, each multiplied by a weight, and adds its bias: `z = w1 x1 + w2 x2 + ... + b`. A hidden neuron passes on `tanh(z)` or `max(0, z)`. The last neuron passes on `sigmoid(z) = 1 / (1 + e^(-z))`, a number between 0 and 1 that is read as the chance that the point should be 1.

## How it learns

The loss of a point is the cross-entropy: `-log(p)` when the right answer is 1 and `-log(1 - p)` when it is 0, where `p` is the answer. For this pair of sigmoid and cross-entropy, the slope at the last neuron is simply `p - y`.

Backpropagation sends this error back. A weight's slope is the error of the neuron it leads to, times the value that came through it. The error of an earlier neuron is the sum of the errors it caused, each times the weight between them, times the slope of its own activation.

| Optimiser | Step for a slope g |
|---|---|
| Plain descent | `rate * g` |
| Momentum | `m = 0.9 m + g`, then `rate * m` |
| Adam | `m = 0.9 m + 0.1 g`, `v = 0.999 v + 0.001 g^2`, both corrected for their start at zero, then `rate * m / (sqrt(v) + 1e-8)` |

L2 adds `L2 * w` to the slope of each weight, not of a bias. The page "One update" shows all of this with real numbers.

## Comparing fairly

The result of one training run depends on the random points and first weights. The Compare page therefore trains each design from several random starts, and all designs get the same starts. It shows every run as a dot, the average, and the lowest and highest result. "Better on training by" is how many points of accuracy the network does better on points it trained on: a large number means it learned these points by heart.

If the dots of two designs overlap a lot, do not call one of them better. Try more starts.

## A recorded comparison

Unseen points answered right, in percent, average and spread over 20 random starts, 1,000 updates each, noise 0.1. Blobs are left out, because every design got all of them right.

| Design | Numbers to learn | Moons | Rings | Checkers | Stripes | Spirals |
|---|---|---|---|---|---|---|
| No hidden layer | 3 | 85.8 ± 1.9 | 52.6 ± 13.8 | 50.9 ± 8.9 | 49.4 ± 5.5 | 64.0 ± 3.0 |
| 1 layer of 4 | 17 | 97.4 ± 4.8 | 99.4 ± 0.5 | 98.2 ± 1.9 | 92.3 ± 6.6 | 78.4 ± 6.8 |
| 1 layer of 12 | 49 | 100.0 ± 0.0 | 100.0 ± 0.2 | 99.8 ± 0.3 | 96.5 ± 1.0 | 96.6 ± 2.9 |
| 2 layers of 8 | 105 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 95.6 ± 2.9 | 98.6 ± 2.3 |
| 2 layers of 8, ReLU | 105 | 100.0 ± 0.0 | 100.0 ± 0.1 | 100.0 ± 0.0 | 96.6 ± 1.2 | 98.4 ± 1.6 |
| 2 layers of 8, plain descent | 105 | 93.1 ± 4.9 | 98.7 ± 2.7 | 99.5 ± 0.7 | 71.3 ± 12.8 | 63.4 ± 2.4 |
| 2 layers of 8, with sines | 121 | 100.0 ± 0.0 | 100.0 ± 0.1 | 100.0 ± 0.2 | 94.6 ± 2.1 | 99.5 ± 0.8 |
| 3 layers of 12 | 361 | 100.0 ± 0.0 | 100.0 ± 0.1 | 99.9 ± 0.2 | 96.4 ± 1.2 | 99.1 ± 1.4 |

"With sines" also sees the sine of x and y. "Plain descent" uses a learning rate of 0.1, the others Adam at 0.01. The [paper](PAPER.md) discusses the numbers.

## The attention page

`src/attention.js` holds one attention head with three tables of weights: a question vector and a label vector for each letter, and an output table for each number. A row shows five different letters, each with a number, and one letter is asked about. The match between a question and a label is their dot product, divided by the square root of the vector length. Softmax turns the matches into shares that add up to 100%, and the answer is the average of the outputs weighted by those shares.

It trains on new random rows with Adam, 16 rows per update. The gradients are worked out by hand and tested against numerical ones. In the tests, 600 updates take it from below 35% to above 97% right on 400 unseen rows. This is a teaching example: a language model has many heads, learns longer vectors and also uses the order of words.

## Using the network in code

```js
import { Network } from './src/network.js';
const net = new Network([2, 8, 8, 1], 'tanh');
net.train([{ x: [0.2, 0.4], y: 1 }], 0.01, { optimiser: 'adam', l2: 0 });
net.predict([0.2, 0.4]);
```

## Support

support@aflah.xyz

Copyright © 2026 Mohammed Aflah
