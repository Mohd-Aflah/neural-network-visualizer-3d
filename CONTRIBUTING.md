# Contributing

Thank you for helping. Small, tested changes are the easiest to take in.

## Set it up

You need Node.js. The workflow on GitHub uses version 22.

```bash
npm ci --ignore-scripts
```

This installs one package, `marked`, which builds the documentation pages. The site itself needs nothing.

## Check your change

The workflow runs these two commands on every push and pull request. Run them before you open a pull request:

```bash
npm run site -- --check
npm test
```

- `npm test` runs the tests in `test/` with the test runner of Node.js. They need no network and no keys. They train small networks, so they take some seconds.
- `npm run site -- --check` fails when the documentation pages are out of date.

There is no lint command. `.prettierrc` holds the settings for formatting: lines of up to 120 characters and single quotes.

## If you change the README or the documentation

The pages in `documentation/` are built from `README.md` and `docs/DOCUMENTATION.md`. Build them again and commit what changes:

```bash
npm run site
```

## If you change the learning code

- The network is in `src/network.js`, the attention head in `src/attention.js`, and settings, links and saved files in `src/lab.js`. These files have no dependencies and run in Node.js, so they can be tested without a browser.
- Add a test that fails without your change. For a gradient, compare it with a numerical one. For a formula, work out a small case by hand.
- `npm run compare` and then `node research/more.mjs` repeat the experiments of the paper and write `research/results.json` and `research/more.json`. The first takes several minutes. Run them when a change could move those numbers, and say so in the pull request.

## Pull requests

- Keep one change to one pull request, and describe what it does and how you checked it.
- Note the change under "Unreleased" in `CHANGELOG.md`.
- For a security problem, do not open a pull request or a public issue. See [SECURITY.md](SECURITY.md).
