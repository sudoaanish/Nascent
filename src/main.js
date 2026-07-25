/**
 * Main Application Orchestrator & Live Training Loop
 */

import * as tf from '@tensorflow/tfjs';
import { HandwritingDataset } from './nn/dataset.js';
import { LiveNeuralNetwork } from './nn/model.js';
import { NetworkCanvasRenderer } from './viz/networkCanvas.js';
import { HeatmapRenderer } from './viz/heatmapCanvas.js';
import { PerformanceCharts } from './viz/charts.js';
import { GuidedTourManager } from './viz/tour.js';

// Application State
let dataset = new HandwritingDataset();
let model = new LiveNeuralNetwork([784, 64, 32, 10]);
let netRenderer = null;
let charts = null;
let tourManager = null;

let isTraining = false;
let trainingTimer = null;
let trainingSpeedMs = 100;

// Canvas Drawing State
let isDrawing = false;
let drawCtx = null;
let currentDigitArray = new Float32Array(784);

document.addEventListener('DOMContentLoaded', () => {
  initDrawingCanvas();
  initConfidenceList();
  initNetworkRenderer();
  initCharts();
  bindUIEvents();

  tourManager = new GuidedTourManager();
  tourManager.init();

  // Load initial seed dataset so model has starting data
  dataset.loadSeedData(10);
  updateDatasetUI();
  updateInference();
});

/* ==========================================================================
   1. DRAWING CANVAS & INFERENCE
   ========================================================================== */

function initDrawingCanvas() {
  const canvas = document.getElementById('drawCanvas');
  drawCtx = canvas.getContext('2d');

  // Fill black
  clearCanvas();

  // Mouse & Touch events
  const startDraw = (e) => {
    isDrawing = true;
    draw(e);
  };

  const endDraw = () => {
    if (!isDrawing) return;
    isDrawing = false;
    drawCtx.beginPath();
    processAndInfer();
  };

  const draw = (e) => {
    if (!isDrawing) return;
    e.preventDefault();

    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;

    const x = (clientX - rect.left) * (canvas.width / rect.width);
    const y = (clientY - rect.top) * (canvas.height / rect.height);

    drawCtx.lineWidth = 22;
    drawCtx.lineCap = 'round';
    drawCtx.lineJoin = 'round';
    drawCtx.strokeStyle = '#ffffff';

    drawCtx.lineTo(x, y);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.moveTo(x, y);

    processAndInfer();
  };

  canvas.addEventListener('mousedown', startDraw);
  canvas.addEventListener('mousemove', draw);
  window.addEventListener('mouseup', endDraw);

  canvas.addEventListener('touchstart', startDraw, { passive: false });
  canvas.addEventListener('touchmove', draw, { passive: false });
  canvas.addEventListener('touchend', endDraw);
}

function clearCanvas() {
  drawCtx.fillStyle = '#000000';
  drawCtx.fillRect(0, 0, 280, 280);
  drawCtx.beginPath();
  processAndInfer();
}

function processAndInfer() {
  const drawCanvas = document.getElementById('drawCanvas');
  const previewCanvas = document.getElementById('previewCanvas');
  const pCtx = previewCanvas.getContext('2d');

  // Downsample 280x280 to 28x28 onto preview canvas
  pCtx.drawImage(drawCanvas, 0, 0, 28, 28);
  const imgData = pCtx.getImageData(0, 0, 28, 28);

  for (let i = 0; i < 784; i++) {
    // Standardize pixel values to 0.0 .. 1.0
    currentDigitArray[i] = imgData.data[i * 4] / 255.0;
  }

  updateInference();
}

function updateInference() {
  if (!model) return;

  const result = model.predictAndInspect(currentDigitArray);
  const probs = result.probabilities;
  const activations = result.activations;

  // Find highest confidence digit
  let topDigit = 0;
  let topProb = 0;
  for (let d = 0; d < 10; d++) {
    if (probs[d] > topProb) {
      topProb = probs[d];
      topDigit = d;
    }
  }

  document.getElementById('predTop').innerText = `Predict: ${topDigit}`;
  document.getElementById('predConf').innerText = `Confidence: ${(topProb * 100).toFixed(1)}%`;

  // Update 10-class confidence bars
  for (let d = 0; d < 10; d++) {
    const fill = document.getElementById(`confFill_${d}`);
    const val = document.getElementById(`confVal_${d}`);
    if (fill && val) {
      const pct = (probs[d] * 100).toFixed(1);
      fill.style.width = `${pct}%`;
      val.innerText = `${pct}%`;

      if (d === topDigit) {
        fill.classList.add('highest');
      } else {
        fill.classList.remove('highest');
      }
    }
  }

  // Pass latest weights & activations to Canvas visualizer
  if (netRenderer) {
    const layersData = model.getWeightsAndBiases();
    netRenderer.updateData(layersData, activations);
  }
}

function initConfidenceList() {
  const container = document.getElementById('confidenceList');
  container.innerHTML = '';

  for (let d = 0; d < 10; d++) {
    const row = document.createElement('div');
    row.className = 'conf-row';
    row.innerHTML = `
      <span class="conf-label">${d}</span>
      <div class="conf-bar-bg">
        <div class="conf-bar-fill" id="confFill_${d}"></div>
      </div>
      <span class="conf-val" id="confVal_${d}">0.0%</span>
    `;
    container.appendChild(row);
  }
}

/* ==========================================================================
   2. VISUALIZERS & METRICS
   ========================================================================== */

function initNetworkRenderer() {
  const canvas = document.getElementById('networkCanvas');
  const tooltip = document.getElementById('vizTooltip');

  netRenderer = new NetworkCanvasRenderer(canvas, tooltip);
  netRenderer.setTopology(model.topology);

  netRenderer.onSelectNeuron((selected) => {
    updateReceptiveFieldInspector(selected);
  });
}

function initCharts() {
  const canvas = document.getElementById('chartCanvas');
  charts = new PerformanceCharts(canvas);
}

function updateReceptiveFieldInspector(selectedNeuron) {
  const receptiveCanvas = document.getElementById('receptiveCanvas');
  const desc = document.getElementById('receptiveDesc');

  if (!selectedNeuron || selectedNeuron.layerIdx === 0) {
    desc.innerText = 'Input layer selected. Hover or click any Hidden or Output Layer neuron to view its learned 28x28 spatial feature filter!';
    return;
  }

  const layersData = model.getWeightsAndBiases();
  if (!layersData || layersData.length === 0) return;

  const targetLayerIdx = selectedNeuron.layerIdx; // 1 = Hidden 1, 2 = Hidden 2, etc.
  const neuronIdx = selectedNeuron.neuronIdx;

  const targetLayerWeightData = layersData[targetLayerIdx - 1];
  if (!targetLayerWeightData) return;

  const { weights, shape, biases } = targetLayerWeightData;
  const [inDim, outDim] = shape;
  const validNeuronIdx = Math.min(neuronIdx, outDim - 1);

  // Extract weight vector coming into validNeuronIdx from previous layer (size: inDim)
  let currentVec = new Float32Array(inDim);
  for (let i = 0; i < inDim; i++) {
    currentVec[i] = weights[i * outDim + validNeuronIdx];
  }

  // Back-project currentVec through earlier layers down to input space (784)
  for (let l = targetLayerIdx - 2; l >= 0; l--) {
    const prevLayerWeightData = layersData[l];
    const pWeights = prevLayerWeightData.weights;
    const [pInDim, pOutDim] = prevLayerWeightData.shape;

    const nextVec = new Float32Array(pInDim);
    for (let pIn = 0; pIn < pInDim; pIn++) {
      let sum = 0;
      for (let pOut = 0; pOut < pOutDim; pOut++) {
        sum += pWeights[pIn * pOutDim + pOut] * currentVec[pOut];
      }
      nextVec[pIn] = sum;
    }
    currentVec = nextVec;
  }

  // currentVec is now 784 elements (composite 28x28 spatial filter)
  let minW = Infinity, maxW = -Infinity;
  for (let i = 0; i < 784; i++) {
    const w = currentVec[i];
    if (w < minW) minW = w;
    if (w > maxW) maxW = w;
  }

  HeatmapRenderer.render28x28(receptiveCanvas, currentVec, minW, maxW, 'weights');

  const isOutput = targetLayerIdx === layersData.length;
  const layerTitle = isOutput ? `Digit ${validNeuronIdx} Output` : `Hidden ${targetLayerIdx} Neuron #${validNeuronIdx}`;
  const biasVal = (biases[validNeuronIdx] || 0).toFixed(3);
  desc.innerText = `${layerTitle} Composite Filter. Bias: ${biasVal}. Lime = Positive weight, Red = Negative filter.`;
}

/* ==========================================================================
   3. DATASET BANK MANAGEMENT
   ========================================================================== */

function bindUIEvents() {
  // Quick Tour button
  const btnStartTour = document.getElementById('btnStartTour');
  if (btnStartTour) {
    btnStartTour.addEventListener('click', () => {
      if (tourManager) tourManager.startTour();
    });
  }

  // Clear drawing canvas button
  document.getElementById('btnClearCanvas').addEventListener('click', clearCanvas);

  // Invert canvas colors button
  document.getElementById('btnInvertCanvas').addEventListener('click', () => {
    const canvas = document.getElementById('drawCanvas');
    const ctx = canvas.getContext('2d');
    const imgData = ctx.getImageData(0, 0, 280, 280);
    for (let i = 0; i < imgData.data.length; i += 4) {
      imgData.data[i] = 255 - imgData.data[i];     // Red
      imgData.data[i+1] = 255 - imgData.data[i+1]; // Green
      imgData.data[i+2] = 255 - imgData.data[i+2]; // Blue
    }
    ctx.putImageData(imgData, 0, 0);
    processAndInfer();
  });

  // Tag digit buttons 0-9
  document.querySelectorAll('.tag-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const digit = btn.getAttribute('data-digit');
      dataset.addSample(currentDigitArray, digit, true);
      updateDatasetUI();
      clearCanvas();
    });
  });

  // Seed dataset button
  document.getElementById('btnSeedData').addEventListener('click', () => {
    dataset.loadSeedData(10);
    updateDatasetUI();
  });

  // Clear dataset button
  document.getElementById('btnClearData').addEventListener('click', () => {
    dataset.clear();
    charts.reset();
    updateDatasetUI();
  });

  // Live Training Loop controls
  document.getElementById('btnToggleTrain').addEventListener('click', toggleTraining);
  document.getElementById('btnStepTrain').addEventListener('click', executeTrainingStep);
  document.getElementById('btnResetWeights').addEventListener('click', () => {
    model.resetWeights();
    charts.reset();
    updateInference();
  });

  // Training Speed Slider
  const speedSlider = document.getElementById('speedSlider');
  speedSlider.addEventListener('input', (e) => {
    trainingSpeedMs = parseInt(e.target.value, 10);
    document.getElementById('speedVal').innerText = `${trainingSpeedMs} ms/epoch`;
  });

  // Topology selection dropdown
  document.getElementById('topologySelect').addEventListener('change', (e) => {
    const parts = e.target.value.split('-').map(Number);
    model.setTopology(parts);
    netRenderer.setTopology(parts);
    charts.reset();
    updateInference();
  });

  // Learning Rate Slider
  const lrSlider = document.getElementById('lrSlider');
  lrSlider.addEventListener('input', (e) => {
    const lr = parseFloat(e.target.value);
    document.getElementById('lrVal').innerText = lr.toString();
    const opt = document.getElementById('optimizerSelect').value;
    model.setHyperparams(lr, opt);
  });

  // Optimizer selection dropdown
  document.getElementById('optimizerSelect').addEventListener('change', (e) => {
    const opt = e.target.value;
    const lr = parseFloat(lrSlider.value);
    model.setHyperparams(lr, opt);
  });

  // Keyboard shortcut listener: Press 0-9 to tag digit instantly!
  window.addEventListener('keydown', (e) => {
    if (e.key >= '0' && e.key <= '9' && !e.ctrlKey && !e.altKey && !e.metaKey) {
      const tagBtn = document.querySelector(`.tag-btn[data-digit="${e.key}"]`);
      if (tagBtn) {
        tagBtn.click();
      }
    }
  });
}

function updateDatasetUI() {
  const counts = dataset.getCountsPerClass();
  const total = dataset.getTotalCount();

  document.getElementById('totalSampleCount').innerText = `${total} samples (${dataset.getUserCount()} drawn)`;

  const grid = document.getElementById('digitCountsGrid');
  grid.innerHTML = '';

  for (let d = 0; d < 10; d++) {
    const chip = document.createElement('div');
    chip.className = 'count-chip';
    chip.innerHTML = `${d}: <span class="num">${counts[d]}</span>`;
    grid.appendChild(chip);
  }
}

/* ==========================================================================
   4. TRAINING LOOP EXECUTION
   ========================================================================== */

function toggleTraining() {
  isTraining = !isTraining;
  const btn = document.getElementById('btnToggleTrain');
  const dot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');

  if (isTraining) {
    btn.innerText = '⏸ Pause Training';
    btn.classList.add('btn-danger');
    dot.className = 'status-dot training';
    statusText.innerText = 'Training Live...';
    runTrainingLoop();
  } else {
    btn.innerText = '▶ Start Live Training';
    btn.classList.remove('btn-danger');
    dot.className = 'status-dot idle';
    statusText.innerText = 'Training Paused';
    if (trainingTimer) clearTimeout(trainingTimer);
  }
}

async function runTrainingLoop() {
  if (!isTraining) return;

  await executeTrainingStep();

  trainingTimer = setTimeout(() => {
    runTrainingLoop();
  }, trainingSpeedMs);
}

let isStepExecuting = false;

async function executeTrainingStep() {
  if (isStepExecuting) return;
  isStepExecuting = true;

  try {
    if (dataset.getTotalCount() === 0) {
      alert('Dataset is empty! Draw and label digits 0-9 or click "Load Seed Dataset" to start training.');
      if (isTraining) toggleTraining();
      return;
    }

    const batchSize = parseInt(document.getElementById('batchSlider').value, 10);
    const batch = dataset.getBatch(tf, Math.min(batchSize, dataset.getTotalCount()), true);

    if (!batch) return;

    const result = await model.trainStep(batch);

    if (result) {
      charts.addMetric(result.loss, result.acc);

      // Trigger visualizer gradient backpropagation particle animation!
      if (netRenderer) {
        netRenderer.triggerBackpropAnimation();
      }
    }

    updateInference();
  } finally {
    isStepExecuting = false;
  }
}
