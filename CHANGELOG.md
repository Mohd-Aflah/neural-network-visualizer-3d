# Changelog

All notable changes to this project are written here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

No release has been tagged yet. The earlier entries are grouped by the day of their commits, as `git log` gives them. `package.json` has said version 2.0.0 since 31 December 2026, and 1.0.0 before that.

## [Unreleased]

### Added

- Tests that compare backpropagation with numerical gradients for ReLU, for a network without a hidden layer and for one with three hidden layers and all seven inputs.
- Tests of one answer worked out by hand, of a network that knows nothing, of the seven inputs and of the patterns without noise.
- A test that follows Momentum and Adam for three updates with the formulas of the documentation.
- Tests of an attention head that knows nothing and of one built by hand.
- `CHANGELOG.md`, `CONTRIBUTING.md` and `SECURITY.md`.

### Fixed

- A change of optimiser while a network trains no longer throws the weights about. The running averages of Momentum were read as those of Adam, and Adam corrected its averages by the count of all updates. Now the averages start at zero when the optimiser changes, and Adam counts its own updates. A network opened from a file starts in the same way. Training with one optimiser from the start gives the same numbers as before.
- A saved network with one layer too many is refused. Before, it was opened as if it fitted its settings.
- A damaged saved network gets the plain message "The weights in this file do not fit its settings." and no longer an error message of the language.

## 2026-12-31

### Added

- Two more patterns to learn, blobs and stripes, and your own points, drawn on the board.
- Three optimisers, weight decay, batch size and seven inputs.
- A page that works out one update number by number.
- A comparison of designs from several random starts, worked out in a separate thread.
- Saved networks and links to an experiment.
- Documentation pages, built from `README.md` and `docs/DOCUMENTATION.md` by `site/build.mjs`. The workflow fails when they are out of date.
- A research paper, `docs/PAPER.md`, with its experiments in `research/`.
- Tests for settings, links, saved files and optimisers.

### Changed

- The page code moved from `src/main.js` into one file for each view.
- `package.json` says version 2.0.0.

### Fixed

- Background calls are marked clearly, and every table has its headings.

## 2026-12-29

### Added

- A page that shows attention learning where to look.
- A workflow that runs the tests on every push and pull request.
- `CNAME`, so the site has its own address, https://neural.aflah.xyz/.

### Changed

- The code is formatted.
- The README links to the project's own address.

### Fixed

- The attention table has proper headers.
- The numbers no longer cover the link on phones.

## 2026-12-28

### Added

- First version: 3D neural network visualizer with live training.
