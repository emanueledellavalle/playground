# Deep playground for continual learning

This is a fork of [TensorFlow Playground](https://github.com/tensorflow/playground),
adapted to teach continual learning in the Streaming Data Analytics course at
Politecnico di Milano. The original is licensed under Apache 2.0 and so is this
fork; the upstream copyright headers are kept in every file.

Catastrophic forgetting is easy to state and hard to picture. The playground
already draws the decision boundary over the whole input space, which makes it
a good place to watch a boundary being overwritten rather than read about it.

## What this fork adds

- **A sequence of tasks.** Tick *Continual learning* in the Data column and
  pick a second dataset. Training spends `epochsPerTask` epochs on the first
  task, then moves to the second. Cyclic mode keeps alternating.
- **A loss per task.** The network trains on one task at a time but is
  evaluated on all of them at every step. The chart draws one curve per task,
  with a dashed line at each task switch. Without this, forgetting is invisible:
  the loss on the task being trained goes down either way.
- **The other task, faded.** The heat map keeps drawing the points of the tasks
  the network is no longer being trained on, so the boundary can be read
  against data it used to fit.
- **Two moons, and rotated copies of it.** Two moons against two moons turned by
  a quarter turn is a domain-incremental pair: same shape, different
  orientation, and a single network can fit both. Any accuracy lost on the
  first one is therefore forgetting rather than an impossible request. The half
  turn is the extreme case: the construction is point symmetric, so a half turn
  gives back the same points with both labels swapped, and no network can fit
  the two together.

## Suggested classroom sequence

1. Two moons alone, continual learning off. Establish that the network fits it.
2. Turn continual learning on, second task a quarter turn, 30 epochs per task.
   Watch the first curve climb the moment the second task starts.
3. Switch the second task to the half turn. The crash is immediate and total.
   Use it to separate interference from genuine contradiction.
4. Turn on cyclic mode and let it run. The curves saw back and forth, which is
   the point: nothing in plain SGD accumulates.

## Original README

Deep playground is an interactive visualization of neural networks, written in
TypeScript using d3.js. We use GitHub issues for tracking new requests and bugs.
Your feedback is highly appreciated!

**If you'd like to contribute, be sure to review the [contribution guidelines](CONTRIBUTING.md).**

## Development

To run the visualization locally, run:
- `npm i` to install dependencies
- `npm run build` to compile the app and place it in the `dist/` directory
- `npm run serve` to serve from the `dist/` directory and open a page on your browser.

For a fast edit-refresh cycle when developing run `npm run serve-watch`.
This starts an http server and re-compiles the TypeScript whenever it changes.
The HTML and CSS are only built once at startup, so after editing `index.html`
or `styles.css` run `npm run build-html` and `npm run build-css` again.

## For owners
To push to production: `git subtree push --prefix dist origin gh-pages`.

This is not an official Google product.
