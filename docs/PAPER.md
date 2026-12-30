# One training run is not enough: small neural networks compared from many random starts in a browser

Mohammed Aflah, 2026. Technical report, not peer reviewed.

## Abstract

Pages that teach neural networks usually show one training run, and readers learn to judge a design from it. This report measures how far that can mislead. A network with backpropagation, written without a library, was trained in 8 designs on 6 patterns of points, from 20 random starts each, 960 runs in total. When the averages of two designs differed by 2 to 5 points of accuracy, a single run of each named the wrong one in 18% of cases and showed no difference in another 26%. Above 5 points it was wrong in 0%. More layers did not help on most patterns, while the choice of optimiser decided two of them. In a second experiment, one attention head learned to answer a lookup question from 13% to 100% right in 100 updates, and stayed at 39% when it was not allowed to choose where to look. The patterns are small and made up, and the methods are known. The value is an open tool in which a reader can repeat every number.

## Introduction

A neural network starts from random numbers. Two runs of the same design can therefore end differently. Research papers have warned for years that results from few random starts are unreliable [1]. Teaching tools rarely show it. A well known example, TensorFlow Playground [2], shows one network at a time, and its reader sees one outcome.

This project adds a comparison page to such a tool, and this report asks three questions:

- How much do results differ between random starts on typical teaching patterns?
- How often does one run of two designs name the wrong one?
- What does an attention head gain from choosing where to look, on a task small enough to follow by hand?

Nothing here is a new method. New is only the setting: the network, the picture, the comparison and these experiments are the same few hundred lines of code.

## Method

**Network.** Fully connected layers with tanh or ReLU, one sigmoid output and cross-entropy loss. Weights start uniform with a spread that depends on the layer size, after Glorot and Bengio [3]. Gradients come from backpropagation [4]. The tests compare each of them with a numerical one.

**Optimisers.** Adam [5] with a learning rate of 0.01, or plain gradient descent with 0.1. Every update uses all training points.

**Patterns.** Blobs, moons, rings, checkers, stripes and spirals: two classes of points on a square, with noise 0.1. Each run draws 240 training points and 400 unseen points. The random start sets both the points and the first weights, so two designs with the same start see the same points.

**Attention head.** A row shows five different letters out of eight, each with a number from 0 to 7. One letter is asked about, and the head must give its number. It has a question vector and a label vector of length 8 for each letter, and compares them by scaled dot product [6]. It trains with Adam on 16 new rows per update.

## Experiments

1. Eight designs on six patterns, 20 random starts, 1,000 updates. The designs were fixed before the runs, and no setting was tuned for a pattern.
2. For every pair of designs with a hidden layer whose averages differ by at least half a point, the runs with equal starts are compared one by one. This counts how often the better design loses or draws.
3. The attention head from 20 random starts, measured on 1,000 unseen rows, against the same head with its choice switched off, so that all five cards count equally.

## Results

**Designs.** Unseen points answered right in percent, average ± standard deviation. All designs solved Blobs, so they are left out.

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

- Without a hidden layer the network can only draw a straight border, which is no better than guessing on rings, checkers and stripes.
- One layer of 12 neurons, 49 numbers, was within half a point of the best design on moons, rings, checkers and stripes. Only spirals gained from a second layer.
- With the same two layers, plain descent scored 63.4 on spirals and 71.3 on stripes, against 98.6 and 95.6 with Adam. More updates or another rate might close this gap. That was not tried.
- Sines as extra inputs gave the best average on spirals, but not on stripes.

**Random starts.** On spirals, the same design gave quite different results:

| Design | Lowest run | Highest run |
|---|---|---|
| No hidden layer | 58.2 | 69.0 |
| 1 layer of 4 | 66.5 | 87.5 |
| 1 layer of 12 | 88.2 | 99.5 |
| 2 layers of 8 | 91.2 | 100.0 |
| 2 layers of 8, ReLU | 94.8 | 100.0 |
| 2 layers of 8, plain descent | 57.8 | 68.5 |
| 2 layers of 8, with sines | 97.0 | 100.0 |
| 3 layers of 12 | 95.2 | 100.0 |

**One run against many.**

| Difference between the averages | Pairs of designs | The better one lost | Both equal |
|---|---|---|---|
| 0.5 to 2 points | 31 | 13% | 25% |
| 2 to 5 points | 13 | 18% | 26% |
| More than 5 points | 22 | 0% | 1% |

**Attention.** Unseen rows answered right in percent:

| Updates | Learns where to look | Weight on the right card | Looks everywhere equally |
|---|---|---|---|
| 0 | 12.8 ± 2.6 | 20.0% | 12.8 ± 2.6 |
| 50 | 99.6 ± 1.3 | 90.2% | 37.4 ± 1.1 |
| 100 | 100.0 ± 0.0 | 99.7% | 38.8 ± 1.6 |
| 200 | 100.0 ± 0.0 | 99.8% | 38.8 ± 1.4 |
| 400 | 100.0 ± 0.0 | 99.9% | 38.4 ± 1.2 |
| 800 | 100.0 ± 0.0 | 99.9% | 38.8 ± 1.4 |

The head that looks everywhere equally cannot know which of five numbers is meant. It can only favour numbers that appear more than once, which explains why it stays far above the 12.5% of a blind guess and far below 100%.

## Discussion

A difference of a few points between two designs is common in practice, and in these runs one try was a poor guide to it. Either the wrong design won or both looked the same in about 44% of cases. Large differences show in one run. So the advice for a reader of a teaching page is simple: believe large differences, repeat small ones.

The comparison page follows from this. It shows every run as a dot, and not only the average.

## Limits

- The patterns are made up, flat and small. The size of these effects will differ on real data.
- The designs were compared at one learning rate for each optimiser and one number of updates. The table does not show the best that each design could reach.
- The random start changes points and weights together, so the report cannot say which of the two causes the spread.
- The pairs of designs share runs, so they are not independent, and no significance test is claimed.
- 20 starts give the averages themselves an error, up to about 3 points in the most uneven cells.
- The lookup task fits an attention head by design. It shows the mechanism and says nothing about language.

## Reproducing this work

With Node.js 22 and no other software:

1. `npm test` checks the gradients and the learning code.
2. `npm run compare` repeats the 960 runs, with three processes, and writes `research/results.json`. It took 12 minutes on a laptop.
3. `node research/more.mjs` does the rest in seconds and writes `research/more.json`.

The random numbers come from fixed starts, so a new run should give the same tables. The Compare page on the site runs the same code with settings you choose.

## References

1. P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup, D. Meger. Deep Reinforcement Learning that Matters. 2017. https://arxiv.org/abs/1709.06560
2. D. Smilkov, S. Carter, D. Sculley, F. B. Viégas, M. Wattenberg. Direct-Manipulation Visualization of Deep Networks. 2017. https://arxiv.org/abs/1708.03788
3. X. Glorot, Y. Bengio. Understanding the difficulty of training deep feedforward neural networks. AISTATS, 2010. https://proceedings.mlr.press/v9/glorot10a.html
4. D. E. Rumelhart, G. E. Hinton, R. J. Williams. Learning representations by back-propagating errors. Nature 323, 533-536, 1986. https://doi.org/10.1038/323533a0
5. D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. 2014. https://arxiv.org/abs/1412.6980
6. A. Vaswani et al. Attention Is All You Need. 2017. https://arxiv.org/abs/1706.03762
