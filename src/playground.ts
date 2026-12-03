/* Copyright 2016 Google Inc. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

import * as nn from "./nn";
import {HeatMap, reduceMatrix} from "./heatmap";
import {
  State,
  datasets,
  regDatasets,
  activations,
  problems,
  regularizations,
  getKeyFromValue,
  Problem
} from "./state";
import {DataGenerator, Example2D, shuffle} from "./dataset";
import {AppendingLineChart} from "./linechart";
import * as d3 from 'd3';

let mainWidth;

// More scrolling
d3.select(".more button").on("click", function() {
  let position = 800;
  d3.transition()
    .duration(1000)
    .tween("scroll", scrollTween(position));
});

function scrollTween(offset) {
  return function() {
    let i = d3.interpolateNumber(window.pageYOffset ||
        document.documentElement.scrollTop, offset);
    return function(t) { scrollTo(0, i(t)); };
  };
}

const RECT_SIZE = 30;
const BIAS_SIZE = 5;
const NUM_SAMPLES_CLASSIFY = 500;
const NUM_SAMPLES_REGRESS = 1200;
const DENSITY = 100;

enum HoverType {
  BIAS, WEIGHT
}

interface InputFeature {
  f: (x: number, y: number) => number;
  label?: string;
}

let INPUTS: {[name: string]: InputFeature} = {
  "x": {f: (x, y) => x, label: "X_1"},
  "y": {f: (x, y) => y, label: "X_2"},
  "xSquared": {f: (x, y) => x * x, label: "X_1^2"},
  "ySquared": {f: (x, y) => y * y,  label: "X_2^2"},
  "xTimesY": {f: (x, y) => x * y, label: "X_1X_2"},
  "sinX": {f: (x, y) => Math.sin(x), label: "sin(X_1)"},
  "sinY": {f: (x, y) => Math.sin(y), label: "sin(X_2)"},
};

let HIDABLE_CONTROLS = [
  ["Show test data", "showTestData"],
  ["Discretize output", "discretize"],
  ["Play button", "playButton"],
  ["Step button", "stepButton"],
  ["Reset button", "resetButton"],
  ["Learning rate", "learningRate"],
  ["Activation", "activation"],
  ["Regularization", "regularization"],
  ["Regularization rate", "regularizationRate"],
  ["Problem type", "problem"],
  ["Which dataset", "dataset"],
  ["Ratio train data", "percTrainData"],
  ["Noise level", "noise"],
  ["Batch size", "batchSize"],
  ["# of hidden layers", "numHiddenLayers"],
];

class Player {
  private timerIndex = 0;
  private isPlaying = false;
  private callback: (isPlaying: boolean) => void = null;

  /** Plays/pauses the player. */
  playOrPause() {
    if (this.isPlaying) {
      this.isPlaying = false;
      this.pause();
    } else {
      this.isPlaying = true;
      if (iter === 0) {
        simulationStarted();
      }
      this.play();
    }
  }

  onPlayPause(callback: (isPlaying: boolean) => void) {
    this.callback = callback;
  }

  play() {
    this.pause();
    this.isPlaying = true;
    if (this.callback) {
      this.callback(this.isPlaying);
    }
    this.start(this.timerIndex);
  }

  pause() {
    this.timerIndex++;
    this.isPlaying = false;
    if (this.callback) {
      this.callback(this.isPlaying);
    }
  }

  private start(localTimerIndex: number) {
    d3.timer(() => {
      if (localTimerIndex < this.timerIndex) {
        return true;  // Done.
      }
      oneStep();
      return false;  // Not done.
    }, 0);
  }
}

let state = State.deserializeState();

// Filter out inputs that are hidden.
state.getHiddenProps().forEach(prop => {
  if (prop in INPUTS) {
    delete INPUTS[prop];
  }
});

let boundary: {[id: string]: number[][]} = {};
let selectedNodeId: string = null;
// Plot the heatmap.
let xDomain: [number, number] = [-6, 6];
let heatMap =
    new HeatMap(300, DENSITY, xDomain, xDomain, d3.select("#heatmap"),
        {showAxes: true});
let linkWidthScale = d3.scale.linear()
  .domain([0, 5])
  .range([1, 10])
  .clamp(true);
let colorScale = d3.scale.linear<string, number>()
                     .domain([-1, 0, 1])
                     .range(["#f59322", "#e8eaeb", "#0877bd"])
                     .clamp(true);
let iter = 0;
let trainData: Example2D[] = [];
let testData: Example2D[] = [];
let network: nn.Node[][] = null;
let lossTrain = 0;
let lossTest = 0;
let player = new Player();
let lineChart = new AppendingLineChart(d3.select("#linechart"),
    ["#777", "black"]);

/**
 * One task of a continual learning sequence: a dataset drawn from its own
 * generator, with its own train/test split. The network sees one task at a
 * time, but is evaluated on all of them at every step.
 */
type Task = {
  key: string;
  train: Example2D[];
  test: Example2D[];
};

/** Colors used for the per-task loss curves, in task order. */
const TASK_COLORS = ["#0877bd", "#f59322", "#2ca02c", "#9467bd"];

/** The task sequence. Outside continual mode this holds a single task. */
let tasks: Task[] = [];
/** Index of the task the network is currently training on. */
let activeTaskIdx = 0;
/** Test loss on every task, recomputed at each step. */
let lossPerTask: number[] = [];
/** Test accuracy on every task, recomputed at each step. */
let accPerTask: number[] = [];
/**
 * The accuracy matrix of the continual learning literature. Row i holds the
 * accuracy on every task, measured when training on task i ended. Rows are
 * frozen at each task switch; the accuracies for the task in progress are
 * read from accPerTask instead.
 */
let accMatrix: number[][] = [];
/** Accuracy on every task at initialisation, the baseline forward transfer
 * is measured against. */
let baselineAcc: number[] = [];
/** How many task switches have happened since the last reset. */
let switchCount = 0;

/** An example kept for rehearsal, with the task it came from. */
type ReplayEntry = {
  point: Example2D;
  task: number;
};

/**
 * The rehearsal memory. It is filled by reservoir sampling over the training
 * sets of the tasks, each added once when its task is first reached, so the
 * buffer ends up holding a roughly even sample of everything seen so far
 * without ever being told where the task boundaries are.
 */
let replayBuffer: ReplayEntry[] = [];
/** How many examples the reservoir has been offered, its n. */
let replaySeen = 0;
/** Which tasks have already been offered to the reservoir. */
let replayAdded: boolean[] = [];

function makeGUI() {
  d3.select("#reset-button").on("click", () => {
    reset();
    userHasInteracted();
    d3.select("#play-pause-button");
  });

  d3.select("#play-pause-button").on("click", function () {
    // Change the button's content.
    userHasInteracted();
    player.playOrPause();
  });

  player.onPlayPause(isPlaying => {
    d3.select("#play-pause-button").classed("playing", isPlaying);
  });

  d3.select("#next-step-button").on("click", () => {
    player.pause();
    userHasInteracted();
    if (iter === 0) {
      simulationStarted();
    }
    oneStep();
  });

  d3.select("#data-regen-button").on("click", () => {
    generateData();
    parametersChanged = true;
  });

  let dataThumbnails = d3.selectAll("canvas[data-dataset]");
  dataThumbnails.on("click", function() {
    let newDataset = datasets[this.dataset.dataset];
    if (newDataset === state.dataset) {
      return; // No-op.
    }
    state.dataset =  newDataset;
    dataThumbnails.classed("selected", false);
    d3.select(this).classed("selected", true);
    generateData();
    parametersChanged = true;
    reset();
  });

  let datasetKey = getKeyFromValue(datasets, state.dataset);
  // Select the dataset according to the current state.
  d3.select(`canvas[data-dataset=${datasetKey}]`)
    .classed("selected", true);

  // Continual learning controls.
  let continual = d3.select("#continual").on("change", function() {
    state.continual = this.checked;
    state.serialize();
    userHasInteracted();
    updateContinualControlsUI();
    generateData();
    parametersChanged = true;
    reset();
  });
  continual.property("checked", state.continual);

  let dataThumbnails2 = d3.selectAll("canvas[data-dataset2]");
  dataThumbnails2.on("click", function() {
    let newDataset = datasets[this.dataset.dataset2];
    if (newDataset === state.dataset2) {
      return; // No-op.
    }
    state.dataset2 = newDataset;
    dataThumbnails2.classed("selected", false);
    d3.select(this).classed("selected", true);
    generateData();
    parametersChanged = true;
    reset();
  });
  d3.select(`canvas[data-dataset2=${getKeyFromValue(datasets, state.dataset2)}]`)
    .classed("selected", true);

  let epochsPerTask = d3.select("#epochsPerTask").on("input", function() {
    state.epochsPerTask = +this.value;
    d3.select("label[for='epochsPerTask'] .value").text(this.value);
    state.serialize();
    userHasInteracted();
    parametersChanged = true;
    reset();
  });
  epochsPerTask.property("value", state.epochsPerTask);
  d3.select("label[for='epochsPerTask'] .value").text(state.epochsPerTask);

  let cyclic = d3.select("#cyclic").on("change", function() {
    state.cyclic = this.checked;
    state.serialize();
    userHasInteracted();
    parametersChanged = true;
    reset();
  });
  cyclic.property("checked", state.cyclic);

  let replay = d3.select("#replay").on("change", function() {
    state.replay = this.checked;
    state.serialize();
    userHasInteracted();
    parametersChanged = true;
    reset();
  });
  replay.property("checked", state.replay);

  let bufferSize = d3.select("#bufferSize").on("input", function() {
    state.bufferSize = +this.value;
    d3.select("label[for='bufferSize'] .value").text(this.value);
    state.serialize();
    userHasInteracted();
    parametersChanged = true;
    reset();
  });
  bufferSize.property("value", state.bufferSize);
  d3.select("label[for='bufferSize'] .value").text(state.bufferSize);

  let showPastTasks = d3.select("#show-past-tasks").on("change", function() {
    state.showPastTasks = this.checked;
    state.serialize();
    updateDataPointsUI();
  });
  showPastTasks.property("checked", state.showPastTasks);

  updateContinualControlsUI();

  let regDataThumbnails = d3.selectAll("canvas[data-regDataset]");
  regDataThumbnails.on("click", function() {
    let newDataset = regDatasets[this.dataset.regdataset];
    if (newDataset === state.regDataset) {
      return; // No-op.
    }
    state.regDataset =  newDataset;
    regDataThumbnails.classed("selected", false);
    d3.select(this).classed("selected", true);
    generateData();
    parametersChanged = true;
    reset();
  });

  let regDatasetKey = getKeyFromValue(regDatasets, state.regDataset);
  // Select the dataset according to the current state.
  d3.select(`canvas[data-regDataset=${regDatasetKey}]`)
    .classed("selected", true);

  d3.select("#add-layers").on("click", () => {
    if (state.numHiddenLayers >= 6) {
      return;
    }
    state.networkShape[state.numHiddenLayers] = 2;
    state.numHiddenLayers++;
    parametersChanged = true;
    reset();
  });

  d3.select("#remove-layers").on("click", () => {
    if (state.numHiddenLayers <= 0) {
      return;
    }
    state.numHiddenLayers--;
    state.networkShape.splice(state.numHiddenLayers);
    parametersChanged = true;
    reset();
  });

  let showTestData = d3.select("#show-test-data").on("change", function() {
    state.showTestData = this.checked;
    state.serialize();
    userHasInteracted();
    updateDataPointsUI();
  });
  // Check/uncheck the checkbox according to the current state.
  showTestData.property("checked", state.showTestData);

  let discretize = d3.select("#discretize").on("change", function() {
    state.discretize = this.checked;
    state.serialize();
    userHasInteracted();
    updateUI();
  });
  // Check/uncheck the checbox according to the current state.
  discretize.property("checked", state.discretize);

  let percTrain = d3.select("#percTrainData").on("input", function() {
    state.percTrainData = this.value;
    d3.select("label[for='percTrainData'] .value").text(this.value);
    generateData();
    parametersChanged = true;
    reset();
  });
  percTrain.property("value", state.percTrainData);
  d3.select("label[for='percTrainData'] .value").text(state.percTrainData);

  let noise = d3.select("#noise").on("input", function() {
    state.noise = this.value;
    d3.select("label[for='noise'] .value").text(this.value);
    generateData();
    parametersChanged = true;
    reset();
  });
  let currentMax = parseInt(noise.property("max"));
  if (state.noise > currentMax) {
    if (state.noise <= 80) {
      noise.property("max", state.noise);
    } else {
      state.noise = 50;
    }
  } else if (state.noise < 0) {
    state.noise = 0;
  }
  noise.property("value", state.noise);
  d3.select("label[for='noise'] .value").text(state.noise);

  let batchSize = d3.select("#batchSize").on("input", function() {
    state.batchSize = this.value;
    d3.select("label[for='batchSize'] .value").text(this.value);
    parametersChanged = true;
    reset();
  });
  batchSize.property("value", state.batchSize);
  d3.select("label[for='batchSize'] .value").text(state.batchSize);

  let activationDropdown = d3.select("#activations").on("change", function() {
    state.activation = activations[this.value];
    parametersChanged = true;
    reset();
  });
  activationDropdown.property("value",
      getKeyFromValue(activations, state.activation));

  let learningRate = d3.select("#learningRate").on("change", function() {
    state.learningRate = +this.value;
    state.serialize();
    userHasInteracted();
    parametersChanged = true;
  });
  learningRate.property("value", state.learningRate);

  let regularDropdown = d3.select("#regularizations").on("change",
      function() {
    state.regularization = regularizations[this.value];
    parametersChanged = true;
    reset();
  });
  regularDropdown.property("value",
      getKeyFromValue(regularizations, state.regularization));

  let regularRate = d3.select("#regularRate").on("change", function() {
    state.regularizationRate = +this.value;
    parametersChanged = true;
    reset();
  });
  regularRate.property("value", state.regularizationRate);

  let problem = d3.select("#problem").on("change", function() {
    state.problem = problems[this.value];
    generateData();
    drawDatasetThumbnails();
    parametersChanged = true;
    reset();
  });
  problem.property("value", getKeyFromValue(problems, state.problem));

  // Add scale to the gradient color map.
  let x = d3.scale.linear().domain([-1, 1]).range([0, 144]);
  let xAxis = d3.svg.axis()
    .scale(x)
    .orient("bottom")
    .tickValues([-1, 0, 1])
    .tickFormat(d3.format("d"));
  d3.select("#colormap g.core").append("g")
    .attr("class", "x axis")
    .attr("transform", "translate(0,10)")
    .call(xAxis);

  // Listen for css-responsive changes and redraw the svg network.

  window.addEventListener("resize", () => {
    let newWidth = document.querySelector("#main-part")
        .getBoundingClientRect().width;
    if (newWidth !== mainWidth) {
      mainWidth = newWidth;
      drawNetwork(network);
      updateUI(true);
    }
  });

  // Hide the text below the visualization depending on the URL.
  if (state.hideText) {
    d3.select("#article-text").style("display", "none");
    d3.select("div.more").style("display", "none");
    d3.select("header").style("display", "none");
  }
}

function updateBiasesUI(network: nn.Node[][]) {
  nn.forEachNode(network, true, node => {
    d3.select(`rect#bias-${node.id}`).style("fill", colorScale(node.bias));
  });
}

function updateWeightsUI(network: nn.Node[][], container) {
  for (let layerIdx = 1; layerIdx < network.length; layerIdx++) {
    let currentLayer = network[layerIdx];
    // Update all the nodes in this layer.
    for (let i = 0; i < currentLayer.length; i++) {
      let node = currentLayer[i];
      for (let j = 0; j < node.inputLinks.length; j++) {
        let link = node.inputLinks[j];
        container.select(`#link${link.source.id}-${link.dest.id}`)
            .style({
              "stroke-dashoffset": -iter / 3,
              "stroke-width": linkWidthScale(Math.abs(link.weight)),
              "stroke": colorScale(link.weight)
            })
            .datum(link);
      }
    }
  }
}

function drawNode(cx: number, cy: number, nodeId: string, isInput: boolean,
    container, node?: nn.Node) {
  let x = cx - RECT_SIZE / 2;
  let y = cy - RECT_SIZE / 2;

  let nodeGroup = container.append("g")
    .attr({
      "class": "node",
      "id": `node${nodeId}`,
      "transform": `translate(${x},${y})`
    });

  // Draw the main rectangle.
  nodeGroup.append("rect")
    .attr({
      x: 0,
      y: 0,
      width: RECT_SIZE,
      height: RECT_SIZE,
    });
  let activeOrNotClass = state[nodeId] ? "active" : "inactive";
  if (isInput) {
    let label = INPUTS[nodeId].label != null ?
        INPUTS[nodeId].label : nodeId;
    // Draw the input label.
    let text = nodeGroup.append("text").attr({
      class: "main-label",
      x: -10,
      y: RECT_SIZE / 2, "text-anchor": "end"
    });
    if (/[_^]/.test(label)) {
      let myRe = /(.*?)([_^])(.)/g;
      let myArray;
      let lastIndex;
      while ((myArray = myRe.exec(label)) != null) {
        lastIndex = myRe.lastIndex;
        let prefix = myArray[1];
        let sep = myArray[2];
        let suffix = myArray[3];
        if (prefix) {
          text.append("tspan").text(prefix);
        }
        text.append("tspan")
        .attr("baseline-shift", sep === "_" ? "sub" : "super")
        .style("font-size", "9px")
        .text(suffix);
      }
      if (label.substring(lastIndex)) {
        text.append("tspan").text(label.substring(lastIndex));
      }
    } else {
      text.append("tspan").text(label);
    }
    nodeGroup.classed(activeOrNotClass, true);
  }
  if (!isInput) {
    // Draw the node's bias.
    nodeGroup.append("rect")
      .attr({
        id: `bias-${nodeId}`,
        x: -BIAS_SIZE - 2,
        y: RECT_SIZE - BIAS_SIZE + 3,
        width: BIAS_SIZE,
        height: BIAS_SIZE,
      }).on("mouseenter", function() {
        updateHoverCard(HoverType.BIAS, node, d3.mouse(container.node()));
      }).on("mouseleave", function() {
        updateHoverCard(null);
      });
  }

  // Draw the node's canvas.
  let div = d3.select("#network").insert("div", ":first-child")
    .attr({
      "id": `canvas-${nodeId}`,
      "class": "canvas"
    })
    .style({
      position: "absolute",
      left: `${x + 3}px`,
      top: `${y + 3}px`
    })
    .on("mouseenter", function() {
      selectedNodeId = nodeId;
      div.classed("hovered", true);
      nodeGroup.classed("hovered", true);
      updateDecisionBoundary(network, false);
      heatMap.updateBackground(boundary[nodeId], state.discretize);
    })
    .on("mouseleave", function() {
      selectedNodeId = null;
      div.classed("hovered", false);
      nodeGroup.classed("hovered", false);
      updateDecisionBoundary(network, false);
      heatMap.updateBackground(boundary[nn.getOutputNode(network).id],
          state.discretize);
    });
  if (isInput) {
    div.on("click", function() {
      state[nodeId] = !state[nodeId];
      parametersChanged = true;
      reset();
    });
    div.style("cursor", "pointer");
  }
  if (isInput) {
    div.classed(activeOrNotClass, true);
  }
  let nodeHeatMap = new HeatMap(RECT_SIZE, DENSITY / 10, xDomain,
      xDomain, div, {noSvg: true});
  div.datum({heatmap: nodeHeatMap, id: nodeId});

}

// Draw network
function drawNetwork(network: nn.Node[][]): void {
  let svg = d3.select("#svg");
  // Remove all svg elements.
  svg.select("g.core").remove();
  // Remove all div elements.
  d3.select("#network").selectAll("div.canvas").remove();
  d3.select("#network").selectAll("div.plus-minus-neurons").remove();

  // Get the width of the svg container.
  let padding = 3;
  let co = d3.select(".column.output").node() as HTMLDivElement;
  let cf = d3.select(".column.features").node() as HTMLDivElement;
  let width = co.offsetLeft - cf.offsetLeft;
  svg.attr("width", width);

  // Map of all node coordinates.
  let node2coord: {[id: string]: {cx: number, cy: number}} = {};
  let container = svg.append("g")
    .classed("core", true)
    .attr("transform", `translate(${padding},${padding})`);
  // Draw the network layer by layer.
  let numLayers = network.length;
  let featureWidth = 118;
  let layerScale = d3.scale.ordinal<number, number>()
      .domain(d3.range(1, numLayers - 1))
      .rangePoints([featureWidth, width - RECT_SIZE], 0.7);
  let nodeIndexScale = (nodeIndex: number) => nodeIndex * (RECT_SIZE + 25);


  let calloutThumb = d3.select(".callout.thumbnail").style("display", "none");
  let calloutWeights = d3.select(".callout.weights").style("display", "none");
  let idWithCallout = null;
  let targetIdWithCallout = null;

  // Draw the input layer separately.
  let cx = RECT_SIZE / 2 + 50;
  let nodeIds = Object.keys(INPUTS);
  let maxY = nodeIndexScale(nodeIds.length);
  nodeIds.forEach((nodeId, i) => {
    let cy = nodeIndexScale(i) + RECT_SIZE / 2;
    node2coord[nodeId] = {cx, cy};
    drawNode(cx, cy, nodeId, true, container);
  });

  // Draw the intermediate layers.
  for (let layerIdx = 1; layerIdx < numLayers - 1; layerIdx++) {
    let numNodes = network[layerIdx].length;
    let cx = layerScale(layerIdx) + RECT_SIZE / 2;
    maxY = Math.max(maxY, nodeIndexScale(numNodes));
    addPlusMinusControl(layerScale(layerIdx), layerIdx);
    for (let i = 0; i < numNodes; i++) {
      let node = network[layerIdx][i];
      let cy = nodeIndexScale(i) + RECT_SIZE / 2;
      node2coord[node.id] = {cx, cy};
      drawNode(cx, cy, node.id, false, container, node);

      // Show callout to thumbnails.
      let numNodes = network[layerIdx].length;
      let nextNumNodes = network[layerIdx + 1].length;
      if (idWithCallout == null &&
          i === numNodes - 1 &&
          nextNumNodes <= numNodes) {
        calloutThumb.style({
          display: null,
          top: `${20 + 3 + cy}px`,
          left: `${cx}px`
        });
        idWithCallout = node.id;
      }

      // Draw links.
      for (let j = 0; j < node.inputLinks.length; j++) {
        let link = node.inputLinks[j];
        let path: SVGPathElement = drawLink(link, node2coord, network,
            container, j === 0, j, node.inputLinks.length,
            layerIdx).node() as any;
        // Show callout to weights.
        let prevLayer = network[layerIdx - 1];
        let lastNodePrevLayer = prevLayer[prevLayer.length - 1];
        if (targetIdWithCallout == null &&
            i === numNodes - 1 &&
            link.source.id === lastNodePrevLayer.id &&
            (link.source.id !== idWithCallout || numLayers <= 5) &&
            link.dest.id !== idWithCallout &&
            prevLayer.length >= numNodes) {
          let midPoint = path.getPointAtLength(path.getTotalLength() * 0.7);
          calloutWeights.style({
            display: null,
            top: `${midPoint.y + 5}px`,
            left: `${midPoint.x + 3}px`
          });
          targetIdWithCallout = link.dest.id;
        }
      }
    }
  }

  // Draw the output node separately.
  cx = width + RECT_SIZE / 2;
  let node = network[numLayers - 1][0];
  let cy = nodeIndexScale(0) + RECT_SIZE / 2;
  node2coord[node.id] = {cx, cy};
  // Draw links.
  for (let i = 0; i < node.inputLinks.length; i++) {
    let link = node.inputLinks[i];
    drawLink(link, node2coord, network, container, i === 0, i,
        node.inputLinks.length, numLayers - 1);
  }
  // Adjust the height of the svg.
  svg.attr("height", maxY);

  // Adjust the height of the features column.
  let height = Math.max(
    getRelativeHeight(calloutThumb),
    getRelativeHeight(calloutWeights),
    getRelativeHeight(d3.select("#network"))
  );
  d3.select(".column.features").style("height", height + "px");
  updateFrozenLinksUI();
}

function getRelativeHeight(selection) {
  let node = selection.node() as HTMLAnchorElement;
  return node.offsetHeight + node.offsetTop;
}

function addPlusMinusControl(x: number, layerIdx: number) {
  let div = d3.select("#network").append("div")
    .classed("plus-minus-neurons", true)
    .style("left", `${x - 10}px`);

  let i = layerIdx - 1;
  let firstRow = div.append("div").attr("class", `ui-numNodes${layerIdx}`);
  firstRow.append("button")
      .attr("class", "mdl-button mdl-js-button mdl-button--icon")
      .on("click", () => {
        let numNeurons = state.networkShape[i];
        if (numNeurons >= 8) {
          return;
        }
        state.networkShape[i]++;
        parametersChanged = true;
        reset();
      })
    .append("i")
      .attr("class", "material-icons")
      .text("add");

  firstRow.append("button")
      .attr("class", "mdl-button mdl-js-button mdl-button--icon")
      .on("click", () => {
        let numNeurons = state.networkShape[i];
        if (numNeurons <= 1) {
          return;
        }
        state.networkShape[i]--;
        parametersChanged = true;
        reset();
      })
    .append("i")
      .attr("class", "material-icons")
      .text("remove");

  let suffix = state.networkShape[i] > 1 ? "s" : "";
  div.append("div").text(
    state.networkShape[i] + " neuron" + suffix
  );

  // Freezing holds this layer's weights and biases fixed while the rest of the
  // network goes on learning. It takes effect immediately and does not reset
  // the network, because freezing a layer partway through training is the
  // whole point.
  let freezeRow = div.append("div").attr("class", "freeze-layer");
  let icon = freezeRow.append("i")
      .attr("class", "material-icons")
      .attr("title",
          "Freeze this layer: its weights and biases stop being updated, " +
          "while the layers before and after it keep learning.")
      .on("click", () => {
        setLayerFrozen(layerIdx, !isLayerFrozen(layerIdx));
        state.serialize();
        userHasInteracted();
        parametersChanged = true;
        renderFreeze();
        updateFrozenLinksUI();
      });

  function renderFreeze() {
    let frozen = isLayerFrozen(layerIdx);
    icon.text(frozen ? "lock" : "lock_open");
    div.classed("frozen", frozen);
  }
  renderFreeze();
}

function updateHoverCard(type: HoverType, nodeOrLink?: nn.Node | nn.Link,
    coordinates?: [number, number]) {
  let hovercard = d3.select("#hovercard");
  if (type == null) {
    hovercard.style("display", "none");
    d3.select("#svg").on("click", null);
    return;
  }
  d3.select("#svg").on("click", () => {
    hovercard.select(".value").style("display", "none");
    let input = hovercard.select("input");
    input.style("display", null);
    input.on("input", function() {
      if (this.value != null && this.value !== "") {
        if (type === HoverType.WEIGHT) {
          (nodeOrLink as nn.Link).weight = +this.value;
        } else {
          (nodeOrLink as nn.Node).bias = +this.value;
        }
        updateUI();
      }
    });
    input.on("keypress", () => {
      if ((d3.event as any).keyCode === 13) {
        updateHoverCard(type, nodeOrLink, coordinates);
      }
    });
    (input.node() as HTMLInputElement).focus();
  });
  let value = (type === HoverType.WEIGHT) ?
    (nodeOrLink as nn.Link).weight :
    (nodeOrLink as nn.Node).bias;
  let name = (type === HoverType.WEIGHT) ? "Weight" : "Bias";
  hovercard.style({
    "left": `${coordinates[0] + 20}px`,
    "top": `${coordinates[1]}px`,
    "display": "block"
  });
  hovercard.select(".type").text(name);
  hovercard.select(".value")
    .style("display", null)
    .text(value.toPrecision(2));
  hovercard.select("input")
    .property("value", value.toPrecision(2))
    .style("display", "none");
}

function drawLink(
    input: nn.Link, node2coord: {[id: string]: {cx: number, cy: number}},
    network: nn.Node[][], container,
    isFirst: boolean, index: number, length: number, destLayerIdx?: number) {
  let line = container.insert("path", ":first-child");
  let source = node2coord[input.source.id];
  let dest = node2coord[input.dest.id];
  let datum = {
    source: {
      y: source.cx + RECT_SIZE / 2 + 2,
      x: source.cy
    },
    target: {
      y: dest.cx - RECT_SIZE / 2,
      x: dest.cy + ((index - (length - 1) / 2) / length) * 12
    }
  };
  let diagonal = d3.svg.diagonal().projection(d => [d.y, d.x]);
  line.attr({
    "marker-start": "url(#markerArrow)",
    class: destLayerIdx != null ? `link link-to-${destLayerIdx}` : "link",
    id: "link" + input.source.id + "-" + input.dest.id,
    d: diagonal(datum, 0)
  });

  // Add an invisible thick link that will be used for
  // showing the weight value on hover.
  container.append("path")
    .attr("d", diagonal(datum, 0))
    .attr("class", "link-hover")
    .on("mouseenter", function() {
      updateHoverCard(HoverType.WEIGHT, input, d3.mouse(this));
    }).on("mouseleave", function() {
      updateHoverCard(null);
    });
  return line;
}

/**
 * Given a neural network, it asks the network for the output (prediction)
 * of every node in the network using inputs sampled on a square grid.
 * It returns a map where each key is the node ID and the value is a square
 * matrix of the outputs of the network for each input in the grid respectively.
 */
function updateDecisionBoundary(network: nn.Node[][], firstTime: boolean) {
  if (firstTime) {
    boundary = {};
    nn.forEachNode(network, true, node => {
      boundary[node.id] = new Array(DENSITY);
    });
    // Go through all predefined inputs.
    for (let nodeId in INPUTS) {
      boundary[nodeId] = new Array(DENSITY);
    }
  }
  let xScale = d3.scale.linear().domain([0, DENSITY - 1]).range(xDomain);
  let yScale = d3.scale.linear().domain([DENSITY - 1, 0]).range(xDomain);

  let i = 0, j = 0;
  for (i = 0; i < DENSITY; i++) {
    if (firstTime) {
      nn.forEachNode(network, true, node => {
        boundary[node.id][i] = new Array(DENSITY);
      });
      // Go through all predefined inputs.
      for (let nodeId in INPUTS) {
        boundary[nodeId][i] = new Array(DENSITY);
      }
    }
    for (j = 0; j < DENSITY; j++) {
      // 1 for points inside the circle, and 0 for points outside the circle.
      let x = xScale(i);
      let y = yScale(j);
      let input = constructInput(x, y);
      nn.forwardProp(network, input);
      nn.forEachNode(network, true, node => {
        boundary[node.id][i][j] = node.output;
      });
      if (firstTime) {
        // Go through all predefined inputs.
        for (let nodeId in INPUTS) {
          boundary[nodeId][i][j] = INPUTS[nodeId].f(x, y);
        }
      }
    }
  }
}

/**
 * Fraction of points the network puts on the correct side of the boundary.
 * The continual learning metrics are defined on accuracy rather than loss, so
 * this is what feeds them.
 */
function getAccuracy(network: nn.Node[][], dataPoints: Example2D[]): number {
  if (dataPoints.length === 0) {
    return 0;
  }
  let correct = 0;
  for (let i = 0; i < dataPoints.length; i++) {
    let dataPoint = dataPoints[i];
    let input = constructInput(dataPoint.x, dataPoint.y);
    let output = nn.forwardProp(network, input);
    if ((output >= 0) === (dataPoint.label >= 0)) {
      correct++;
    }
  }
  return correct / dataPoints.length;
}

function getLoss(network: nn.Node[][], dataPoints: Example2D[]): number {
  let loss = 0;
  for (let i = 0; i < dataPoints.length; i++) {
    let dataPoint = dataPoints[i];
    let input = constructInput(dataPoint.x, dataPoint.y);
    let output = nn.forwardProp(network, input);
    loss += nn.Errors.SQUARE.error(output, dataPoint.label);
  }
  return loss / dataPoints.length;
}

function updateUI(firstStep = false) {
  // Update the links visually.
  updateWeightsUI(network, d3.select("g.core"));
  // Update the bias values visually.
  updateBiasesUI(network);
  // Get the decision boundary of the network.
  updateDecisionBoundary(network, firstStep);
  let selectedId = selectedNodeId != null ?
      selectedNodeId : nn.getOutputNode(network).id;
  heatMap.updateBackground(boundary[selectedId], state.discretize);

  // Update all decision boundaries.
  d3.select("#network").selectAll("div.canvas")
      .each(function(data: {heatmap: HeatMap, id: string}) {
    data.heatmap.updateBackground(reduceMatrix(boundary[data.id], 10),
        state.discretize);
  });

  function zeroPad(n: number): string {
    let pad = "000000";
    return (pad + n).slice(-pad.length);
  }

  function addCommas(s: string): string {
    return s.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function humanReadable(n: number): string {
    return n.toFixed(3);
  }

  // Update loss and iteration number.
  d3.select("#loss-train").text(humanReadable(lossTrain));
  d3.select("#loss-test").text(humanReadable(lossTest));
  d3.select("#iter-number").text(addCommas(zeroPad(iter)));
  lineChart.addDataPoint(
      isContinual() ? lossPerTask : [lossTrain, lossTest]);
  updateTaskLossUI(humanReadable);
  updateClMetricsUI();
}

/** Writes one loss figure per task, next to the chart. */
function updateTaskLossUI(format: (n: number) => string): void {
  let container = d3.select("#task-losses");
  container.style("display", isContinual() ? null : "none");
  if (!isContinual()) {
    return;
  }
  let rows = container.selectAll("div.task-loss").data(tasks);
  rows.enter().append("div").attr("class", "task-loss");
  rows.html((task: Task, i: number) => {
    let color = TASK_COLORS[i % TASK_COLORS.length];
    let active = i === activeTaskIdx ? " &#9664;" : "";
    return `<span class="swatch" style="background:${color}"></span>` +
        `T${i + 1} ${task.key}: loss ` +
        `<span class="value">${format(lossPerTask[i] || 0)}</span>` +
        ` &middot; acc <span class="value">` +
        `${(accPerTask[i] || 0).toFixed(2)}</span>` +
        (isReplaying() ?
            ` &middot; mem <span class="value">` +
            `${replayBuffer.filter(entry => entry.task === i).length}` +
            `</span>` : "") +
        active;
  });
  rows.exit().remove();
}

type ClMetrics = {
  /** Mean accuracy over the tasks seen so far. */
  avgAccuracy: number;
  /** Mean change on earlier tasks since each was learnt. Negative is forgetting. */
  backwardTransfer: number;
  /** Mean head start on each task from having trained on the earlier ones. */
  forwardTransfer: number;
  /** Mean drop from the best accuracy ever reached on each earlier task. */
  forgetting: number;
  /** False until the first task switch, when the transfer terms mean nothing. */
  defined: boolean;
};

/**
 * The four figures the continual learning literature reports, following
 * Lopez-Paz and Ranzato for transfer and Chaudhry et al. for forgetting.
 *
 * They are computed over the tasks seen so far rather than at the very end of
 * the sequence, so that they can be watched while training runs. On the last
 * task of a single pass the values coincide with the usual definitions.
 */
function computeClMetrics(): ClMetrics {
  let k = Math.min(switchCount, Math.max(tasks.length - 1, 0));
  let avg = 0;
  for (let j = 0; j <= k; j++) {
    avg += accPerTask[j] || 0;
  }
  avg /= (k + 1);

  if (k === 0) {
    return {
      avgAccuracy: avg, backwardTransfer: 0, forwardTransfer: 0,
      forgetting: 0, defined: false
    };
  }

  let bwt = 0;
  let forgetting = 0;
  for (let j = 0; j < k; j++) {
    bwt += accPerTask[j] - accMatrix[j][j];
    // The best this task ever reached, over every row recorded before the
    // current one.
    let best = accMatrix[j][j];
    for (let l = j; l < k; l++) {
      best = Math.max(best, accMatrix[l][j]);
    }
    forgetting += best - accPerTask[j];
  }

  let fwt = 0;
  for (let j = 1; j <= k; j++) {
    fwt += accMatrix[j - 1][j] - baselineAcc[j];
  }

  return {
    avgAccuracy: avg,
    backwardTransfer: bwt / k,
    forwardTransfer: fwt / k,
    forgetting: forgetting / k,
    defined: true
  };
}

/**
 * Draws the accuracy matrix and the four summary figures. The matrix is there
 * because the definitions are hard to hold in the head and easy to read off a
 * table: every figure below it is a combination of these cells.
 */
function updateClMetricsUI(): void {
  let container = d3.select("#cl-metrics");
  container.style("display", isContinual() ? null : "none");
  if (!isContinual()) {
    return;
  }

  let k = Math.min(switchCount, tasks.length - 1);
  let head = tasks.map((task, j) => `<th>T${j + 1}</th>`).join("");
  let rows = "";
  for (let i = 0; i < k; i++) {
    let cells = tasks.map((task, j) =>
        `<td>${accMatrix[i][j].toFixed(2)}</td>`).join("");
    rows += `<tr><th>after T${i + 1}</th>${cells}</tr>`;
  }
  rows += `<tr class="now"><th>now</th>` +
      tasks.map((task, j) =>
          `<td>${(accPerTask[j] || 0).toFixed(2)}</td>`).join("") +
      `</tr>`;

  let m = computeClMetrics();
  let signed = (v: number) =>
      m.defined ? (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(3) : "\u2014";
  let plain = (v: number) => m.defined ? v.toFixed(3) : "\u2014";

  let scores = [
    ["Average accuracy", m.avgAccuracy.toFixed(3),
     "Mean accuracy over the tasks seen so far."],
    ["Backward transfer", signed(m.backwardTransfer),
     "How much the earlier tasks changed since each was learnt. Negative means forgetting."],
    ["Forward transfer", signed(m.forwardTransfer),
     "How much training on the earlier tasks helped a task before it was seen, " +
     "compared with the untrained network."],
    ["Forgetting", plain(m.forgetting),
     "Mean drop from the best accuracy ever reached on each earlier task. " +
     "With two tasks this is exactly the opposite of backward transfer."]
  ].map(entry =>
      `<tr title="${entry[2]}"><th>${entry[0]}</th><td>${entry[1]}</td></tr>`
  ).join("");

  container.html(
      `<div class="cl-title">Accuracy per task</div>` +
      `<table class="acc-matrix"><tr><th></th>${head}</tr>${rows}</table>` +
      `<table class="cl-scores">${scores}</table>`);
}

/**
 * Rebuilds the loss chart, because the number of curves changes with the
 * number of tasks.
 */
function rebuildLineChart(): void {
  d3.select("#linechart").html("");
  let colors = isContinual() ?
      tasks.map((task, i) => TASK_COLORS[i % TASK_COLORS.length]) :
      ["#777", "black"];
  lineChart = new AppendingLineChart(d3.select("#linechart"), colors);
}

function constructInputIds(): string[] {
  let result: string[] = [];
  for (let inputName in INPUTS) {
    if (state[inputName]) {
      result.push(inputName);
    }
  }
  return result;
}

function constructInput(x: number, y: number): number[] {
  let input: number[] = [];
  for (let inputName in INPUTS) {
    if (state[inputName]) {
      input.push(INPUTS[inputName].f(x, y));
    }
  }
  return input;
}

/** One forward and backward pass, accumulating the gradient. */
function trainOnPoint(point: Example2D): void {
  let input = constructInput(point.x, point.y);
  nn.forwardProp(network, input);
  nn.backProp(network, point.label, nn.Errors.SQUARE);
}

function oneStep(): void {
  iter++;
  let frozen = frozenLayerFlags();
  // Move to the next task when the schedule says so.
  let idx = currentTaskIdx();
  if (idx !== activeTaskIdx) {
    // accPerTask still holds the accuracies measured at the end of training on
    // the task being left, which is exactly what row activeTaskIdx records.
    accMatrix[activeTaskIdx] = accPerTask.slice();
    switchCount++;
    selectTask(idx);
    lineChart.addMarker();
  }
  trainData.forEach((point, i) => {
    trainOnPoint(point);
    // Experience replay: alongside each incoming example, rehearse one drawn
    // from memory. Both land in the same accumulated gradient, and
    // updateWeights averages over the count, so the step size is unchanged.
    if (isReplaying() && replayBuffer.length > 0) {
      let drawn = replayBuffer[Math.floor(Math.random() * replayBuffer.length)];
      trainOnPoint(drawn.point);
    }
    if ((i + 1) % state.batchSize === 0) {
      nn.updateWeights(network, state.learningRate, state.regularizationRate,
          frozen);
    }
  });
  // Compute the loss on the active task, and on every task seen so far. The
  // second one is what makes forgetting visible: it keeps measuring tasks the
  // network is no longer being trained on.
  lossTrain = getLoss(network, trainData);
  lossTest = getLoss(network, testData);
  lossPerTask = tasks.map(task => getLoss(network, task.test));
  accPerTask = tasks.map(task => getAccuracy(network, task.test));
  updateUI();
}

export function getOutputWeights(network: nn.Node[][]): number[] {
  let weights: number[] = [];
  for (let layerIdx = 0; layerIdx < network.length - 1; layerIdx++) {
    let currentLayer = network[layerIdx];
    for (let i = 0; i < currentLayer.length; i++) {
      let node = currentLayer[i];
      for (let j = 0; j < node.outputs.length; j++) {
        let output = node.outputs[j];
        weights.push(output.weight);
      }
    }
  }
  return weights;
}

function reset(onStartup=false) {
  rebuildLineChart();
  state.serialize();
  if (!onStartup) {
    userHasInteracted();
  }
  player.pause();

  let suffix = state.numHiddenLayers !== 1 ? "s" : "";
  d3.select("#layers-label").text("Hidden layer" + suffix);
  d3.select("#num-layers").text(state.numHiddenLayers);

  // Make a simple network.
  iter = 0;
  let numInputs = constructInput(0 , 0).length;
  let shape = [numInputs].concat(state.networkShape).concat([1]);
  let outputActivation = (state.problem === Problem.REGRESSION) ?
      nn.Activations.LINEAR : nn.Activations.TANH;
  network = nn.buildNetwork(shape, state.activation, outputActivation,
      state.regularization, constructInputIds(), state.initZero);
  clearReplayBuffer();
  selectTask(currentTaskIdx());
  lossTrain = getLoss(network, trainData);
  lossTest = getLoss(network, testData);
  lossPerTask = tasks.map(task => getLoss(network, task.test));
  // Accuracy before any training is the baseline forward transfer is read
  // against, so it has to be taken on the freshly built network.
  baselineAcc = tasks.map(task => getAccuracy(network, task.test));
  accPerTask = baselineAcc.slice();
  accMatrix = tasks.map(() => tasks.map(() => 0));
  switchCount = 0;
  drawNetwork(network);
  updateUI(true);
};

function initTutorial() {
  if (state.tutorial == null || state.tutorial === '' || state.hideText) {
    return;
  }
  // Remove all other text.
  d3.selectAll("article div.l--body").remove();
  let tutorial = d3.select("article").append("div")
    .attr("class", "l--body");
  // Insert tutorial text.
  d3.html(`tutorials/${state.tutorial}.html`, (err, htmlFragment) => {
    if (err) {
      throw err;
    }
    tutorial.node().appendChild(htmlFragment);
    // If the tutorial has a <title> tag, set the page title to that.
    let title = tutorial.select("title");
    if (title.size()) {
      d3.select("header h1").style({
        "margin-top": "20px",
        "margin-bottom": "20px",
      })
      .text(title.text());
      document.title = title.text();
    }
  });
}

/**
 * The task sequence only makes sense for classification, and the extra
 * controls are noise until continual learning is switched on.
 */
function updateContinualControlsUI(): void {
  let isClassification = state.problem === Problem.CLASSIFICATION;
  d3.select(".ui-continual").style("display", isClassification ? null : "none");
  d3.select("#continual-controls")
    .style("display", isClassification && state.continual ? null : "none");
}

function drawDatasetThumbnails() {
  function renderThumbnail(canvas, dataGenerator) {
    let w = 100;
    let h = 100;
    canvas.setAttribute("width", w);
    canvas.setAttribute("height", h);
    let context = canvas.getContext("2d");
    let data = dataGenerator(200, 0);
    data.forEach(function(d) {
      context.fillStyle = colorScale(d.label);
      context.fillRect(w * (d.x + 6) / 12, h * (d.y + 6) / 12, 4, 4);
    });
    d3.select(canvas.parentNode).style("display", null);
  }
  d3.selectAll(".dataset").style("display", "none");

  if (state.problem === Problem.CLASSIFICATION) {
    for (let dataset in datasets) {
      let dataGenerator = datasets[dataset];
      let canvas: any =
          document.querySelector(`canvas[data-dataset=${dataset}]`);
      if (canvas != null) {
        renderThumbnail(canvas, dataGenerator);
      }
      let canvas2: any =
          document.querySelector(`canvas[data-dataset2=${dataset}]`);
      if (canvas2 != null) {
        renderThumbnail(canvas2, dataGenerator);
      }
    }
  }
  if (state.problem === Problem.REGRESSION) {
    for (let regDataset in regDatasets) {
      let canvas: any =
          document.querySelector(`canvas[data-regDataset=${regDataset}]`);
      let dataGenerator = regDatasets[regDataset];
      renderThumbnail(canvas, dataGenerator);
    }
  }
}

function hideControls() {
  // Set display:none to all the UI elements that are hidden.
  let hiddenProps = state.getHiddenProps();
  hiddenProps.forEach(prop => {
    let controls = d3.selectAll(`.ui-${prop}`);
    if (controls.size() === 0) {
      console.warn(`0 html elements found with class .ui-${prop}`);
    }
    controls.style("display", "none");
  });

  // Also add checkbox for each hidable control in the "use it in classrom"
  // section.
  let hideControls = d3.select(".hide-controls");
  HIDABLE_CONTROLS.forEach(([text, id]) => {
    let label = hideControls.append("label")
      .attr("class", "mdl-checkbox mdl-js-checkbox mdl-js-ripple-effect");
    let input = label.append("input")
      .attr({
        type: "checkbox",
        class: "mdl-checkbox__input",
      });
    if (hiddenProps.indexOf(id) === -1) {
      input.attr("checked", "true");
    }
    input.on("change", function() {
      state.setHideProperty(id, !this.checked);
      state.serialize();
      userHasInteracted();
      d3.select(".hide-controls-link")
        .attr("href", window.location.href);
    });
    label.append("span")
      .attr("class", "mdl-checkbox__label label")
      .text(text);
  });
  d3.select(".hide-controls-link")
    .attr("href", window.location.href);
}

/**
 * The generators making up the current task sequence. Regression and the
 * single-task mode both yield a sequence of length one, so the rest of the
 * code can treat every case the same way.
 */
/**
 * Whether the task sequence is actually in effect. The checkbox alone is not
 * enough: a sequence of tasks only makes sense for classification, and the
 * list of tasks has to have been built already.
 */
function isContinual(): boolean {
  return state.continual && state.problem === Problem.CLASSIFICATION &&
      tasks.length > 1;
}

function taskGenerators(): DataGenerator[] {
  if (state.problem === Problem.REGRESSION) {
    return [state.regDataset];
  }
  return state.continual ? [state.dataset, state.dataset2] : [state.dataset];
}

/**
 * Which task the network should be training on at the current iteration.
 * Training spends `epochsPerTask` iterations on each task in turn. Once the
 * last task is reached the sequence either stays there or starts over,
 * depending on whether cyclic mode is on.
 */
function currentTaskIdx(): number {
  if (!isContinual()) {
    return 0;
  }
  let block = Math.floor(iter / state.epochsPerTask);
  return state.cyclic ?
      block % tasks.length : Math.min(block, tasks.length - 1);
}

function isLayerFrozen(layerIdx: number): boolean {
  return state.frozenLayers.indexOf(layerIdx) !== -1;
}

function setLayerFrozen(layerIdx: number, frozen: boolean): void {
  let at = state.frozenLayers.indexOf(layerIdx);
  if (frozen && at === -1) {
    state.frozenLayers.push(layerIdx);
  } else if (!frozen && at !== -1) {
    state.frozenLayers.splice(at, 1);
  }
}

/**
 * A flag per network layer, true where that layer is held fixed. Indices left
 * over from a deeper network are ignored rather than carried along.
 */
function frozenLayerFlags(): boolean[] {
  let flags: boolean[] = [];
  state.frozenLayers.forEach(layerIdx => {
    if (layerIdx >= 1 && layerIdx <= state.numHiddenLayers) {
      flags[layerIdx] = true;
    }
  });
  return flags;
}

/** Fades the links coming into every frozen layer. */
function updateFrozenLinksUI(): void {
  d3.selectAll("#network path.link").classed("frozen", false);
  state.frozenLayers.forEach(layerIdx => {
    d3.selectAll(`#network path.link-to-${layerIdx}`).classed("frozen", true);
  });
}

/** Whether examples are being rehearsed from the buffer. */
function isReplaying(): boolean {
  return isContinual() && state.replay && state.bufferSize > 0;
}

/**
 * Offers a task's training set to the reservoir. Each example replaces a
 * random slot with probability bufferSize / replaySeen, which keeps the buffer
 * a uniform sample of everything offered so far.
 */
function addToReplayBuffer(points: Example2D[], task: number): void {
  for (let i = 0; i < points.length; i++) {
    replaySeen++;
    if (replayBuffer.length < state.bufferSize) {
      replayBuffer.push({point: points[i], task: task});
    } else {
      let slot = Math.floor(Math.random() * replaySeen);
      if (slot < state.bufferSize) {
        replayBuffer[slot] = {point: points[i], task: task};
      }
    }
  }
}

function clearReplayBuffer(): void {
  replayBuffer = [];
  replaySeen = 0;
  replayAdded = tasks.map(() => false);
}

/** Points the network is training on move to the foreground. */
function selectTask(idx: number): void {
  if (tasks.length === 0) {
    return;
  }
  activeTaskIdx = idx;
  trainData = tasks[idx].train;
  testData = tasks[idx].test;
  if (!replayAdded[idx]) {
    replayAdded[idx] = true;
    addToReplayBuffer(tasks[idx].train, idx);
  }
  updateDataPointsUI();
}

function updateDataPointsUI(): void {
  heatMap.updatePoints(trainData);
  heatMap.updateTestPoints(state.showTestData ? testData : []);
  let past: Example2D[] = [];
  if (isContinual() && state.showPastTasks) {
    tasks.forEach((task, i) => {
      if (i !== activeTaskIdx) {
        past = past.concat(task.train);
      }
    });
  }
  heatMap.updatePastPoints(past);
  heatMap.updateReplayPoints(
      isReplaying() ? replayBuffer.map(entry => entry.point) : []);
}

function generateData(firstTime = false) {
  if (!firstTime) {
    // Change the seed.
    state.seed = Math.random().toFixed(5);
    state.serialize();
    userHasInteracted();
  }
  Math.seedrandom(state.seed);
  let numSamples = (state.problem === Problem.REGRESSION) ?
      NUM_SAMPLES_REGRESS : NUM_SAMPLES_CLASSIFY;
  tasks = taskGenerators().map((generator, i) => {
    let data = generator(numSamples, state.noise / 100);
    // Shuffle the data in-place.
    shuffle(data);
    // Split into train and test data.
    let splitIndex = Math.floor(data.length * state.percTrainData / 100);
    return {
      key: getKeyFromValue(datasets, generator) || `task ${i + 1}`,
      train: data.slice(0, splitIndex),
      test: data.slice(splitIndex)
    };
  });
  lossPerTask = tasks.map(() => 0);
  selectTask(currentTaskIdx());
}

let firstInteraction = true;
let parametersChanged = false;

function userHasInteracted() {
  if (!firstInteraction) {
    return;
  }
  firstInteraction = false;
  let page = 'index';
  if (state.tutorial != null && state.tutorial !== '') {
    page = `/v/tutorials/${state.tutorial}`;
  }
  ga('set', 'page', page);
  ga('send', 'pageview', {'sessionControl': 'start'});
}

function simulationStarted() {
  ga('send', {
    hitType: 'event',
    eventCategory: 'Starting Simulation',
    eventAction: parametersChanged ? 'changed' : 'unchanged',
    eventLabel: state.tutorial == null ? '' : state.tutorial
  });
  parametersChanged = false;
}

drawDatasetThumbnails();
initTutorial();
makeGUI();
generateData(true);
reset(true);
hideControls();
