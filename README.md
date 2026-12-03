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
- **Replay, the first remedy.** Tick *Replay* and the network rehearses one
  example drawn from a memory buffer alongside each incoming example. The
  buffer is filled by reservoir sampling over the training sets, so it holds a
  uniform sample of everything seen so far without ever being told where the
  task boundaries are: with two tasks and fifty slots it settles near a 26/24
  split by itself. Its examples are drawn solid on the heat map, which shows
  how few of them are enough to hold the earlier boundary in place. The *mem*
  figure beside each task counts the buffered examples that came from it.
- **Freezing whole layers.** A small lock sits under the neuron count of each
  hidden layer. Clicking it holds that layer's weights and biases fixed while
  the rest of the network goes on learning, and the links feeding it fade so
  the frozen part is visible at a glance. It takes effect at once and does not
  reset the network, because locking a layer partway through the sequence is
  the case worth showing: train the first task, freeze the features, then let
  only what is left adapt to the second.
- **The metrics the literature reports.** Below the heat map sits the accuracy
  matrix: row *after Ti* holds the accuracy on every task at the moment
  training on task *i* ended, and row *now* holds the current accuracies. The
  four figures under it are all combinations of those cells: average accuracy,
  backward transfer and forward transfer as defined by Lopez-Paz and Ranzato,
  and forgetting as defined by Chaudhry et al. They are computed over the tasks
  seen so far rather than only at the end, so they can be watched while
  training runs, and on the last task of a single pass they coincide with the
  usual definitions. Hovering a name shows what it measures.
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
5. Read the matrix out loud before reading the four figures. Students who have
   seen the cells produce the numbers stop treating the numbers as magic.
6. Train the first task, then lock the first hidden layer just as the switch
   happens. Ask the class to predict what that does to each task before
   running it. Most will predict the first task is now safe.
7. Back to the quarter turn, then tick *Replay*. On one run of thirty epochs
   per task, backward transfer went from -0.148 to -0.040 and average accuracy
   from 0.926 to 0.966, with fifty remembered examples out of five hundred.
   Then drag the memory size down to ten and back up, and let the class watch
   where the curve stops being worth the memory.

## Freezing does not protect the first task, and that is the lesson

The obvious guess is that freezing the early layers protects what the first
task learnt. Three runs of the same configuration say otherwise. Two moons
against the quarter turn, thirty epochs per task, nothing frozen until the
switch, then:

| frozen at the switch | backward transfer | accuracy on T1 | accuracy on T2 |
|---|---|---|---|
| nothing | -0.100 | 0.79 | 1.00 |
| first hidden layer | -0.220 | 0.73 | 0.94 |
| both hidden layers | -0.200 | 0.70 | 0.94 |

Freezing made forgetting worse, not better, and even with both hidden layers
locked the network still fitted the second task to 0.94. These are single runs
and the figures move by a few hundredths between them, so repeat them in class
rather than quoting them.

The mechanism is worth drawing out. What encodes the first task's decision is
not only the features; it is also the mapping from those features to the
output. The output layer is never frozen, and on this network it is three
numbers. Three numbers are enough to flip the decision, so the first task is
overwritten whatever the trunk is doing. Freeze everything and nothing learns
at all.

That is the honest route into why parameter isolation methods do not simply
freeze shared weights. They give each task parameters of its own, whether by
masking, by allocating separate units or by growing the network. Students who
have watched freezing fail here have a reason to want that.

## A note on the two task case

With two tasks, forgetting is exactly the opposite of backward transfer: both
reduce to the gap between the accuracy on the first task when it was learnt and
its accuracy now. The two definitions only come apart from three tasks on, when
backward transfer keeps comparing against the accuracy at the moment each task
was learnt while forgetting compares against the best that task ever reached.
Worth saying in class, so that the coincidence is not mistaken for a rule.

Forward transfer is often negative here, and that is not a bug. Training on two
moons leaves a boundary that is actively wrong for the quarter turn version, so
the network starts the second task below the accuracy of an untrained one.

## Why replay cannot rescue the half turn

The half turn returns the same points with both labels swapped, so the two
tasks are logical negations of each other. Any classifier whatsoever scores
`acc(T1) + acc(T2) = 1` on them. Average accuracy is therefore pinned at 0.5,
and no amount of replay, regularisation or capacity can move it: a method can
only choose where on that trade-off to sit.

Turning replay on against the half turn makes the point. On one run the network
ended at 0.04 on the first task and 0.95 on the second, for an average of 0.496.
Replay did not split the difference; the second task simply outvoted the buffer,
because it supplies every incoming example while the buffer supplies a sample
of which roughly half belongs to the second task anyway.

This is worth separating from forgetting explicitly. Forgetting is a method
failing to retain what it could have retained. The half turn is a task pair
with no joint solution, and recognising the difference is most of what makes
continual learning results readable.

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
