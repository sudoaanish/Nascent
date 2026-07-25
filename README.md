<div align="center">

  <img src="public/logo-transparent.png" alt="Nascent Logo" width="180" />

  # Nascent

  **Interactive In-Browser Neural Network Visualizer and Live Training Engine**

  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
  [![Framework: TensorFlow.js](https://img.shields.io/badge/Engine-TensorFlow.js_v4.22-orange.svg)](https://js.tensorflow.org)
  [![Build Tool: Vite](https://img.shields.io/badge/Bundler-Vite_v6.2-646CFF.svg)](https://vitejs.dev/)
  [![Platform: GitHub Pages](https://img.shields.io/badge/Deployment-GitHub_Pages-222222.svg)](https://github.com/sudoaanish/nascent)
  [![JavaScript: ES Modules](https://img.shields.io/badge/JS-ES6%2B_Modules-F7DF1E.svg)](https://developer.mozilla.org)

  *Watch a Multi-Layer Perceptron learn to recognize handwriting live in real time.*

</div>

---

## Overview

**Nascent** is an open-source, interactive web application designed to visualize the internal mechanics of artificial neural networks as they train live inside the browser. Unlike traditional demonstrations that either serve pre-trained weights or run background training invisibly, Nascent exposes real-time weight magnitudes, node activation glows, gradient backpropagation flows, and receptive field heatmaps during every epoch.

Users can draw custom handwriting digits (0-9) to bootstrap their own dataset from scratch, or seed the network with baseline synthetic data to observe convergence from random initialization.

---

## Key Features

### 1. Interactive Drawing & Dataset Bootstrapping
- **28x28 Grayscale Downsampling**: Draw on a high-resolution input canvas with real-time downsampling to standard 28x28 grayscale tensors.
- **Rapid Keyboard Tagging**: Use numerical hotkeys (`0` through `9`) to quickly label drawn samples.
- **Handwriting Bank & Synthetic Seeding**: Load baseline synthetic datasets or build custom handwriting collections with live class count metrics.

### 2. Real-Time Neural Graph & Weight Animations
- **Magnitude-Encoded Connections**: Dynamic rendering of connection edges colored by weight sign (Electric Lime for positive weights, Crimson for negative weights) with line thickness proportional to weight magnitude.
- **Activation Intensity Glows**: Real-time cyan node glow intensity reflecting layer activations during forward passes.
- **Gradient Backpropagation Flow**: Animated particle streams moving backwards from output to input layers during loss minimization steps.

### 3. Composite Receptive Field Inspector
- **28x28 Feature Detectors**: Hover or click any neuron across hidden or output layers to render its composite 28x28 spatial feature filter.
- **Multi-Layer Back-Projection**: Mathematical back-projection ($W_1 \cdot W_2 \cdots W_L$) calculating the exact linear pixel combinations that excite each specific neuron.

### 4. Interactive Training Loop & Performance Dashboard
- **Execution Controls**: Play, pause, step single epochs, reset weights, and adjust training speed from 20ms to 1000ms per epoch.
- **Hyperparameter Tuning**: Real-time selection of hidden layer topology (`784 -> 64 -> 32 -> 10`, `784 -> 32 -> 16 -> 10`), optimizer selection (Adam, SGD), learning rate, and batch size.
- **Performance Metrics**: Real-time rendering of Loss and Accuracy curves.

---

## Live Demo

Access the live web application: **[https://sudoaanish.github.io/Nascent/](https://sudoaanish.github.io/Nascent/)**

### Quick Usage Guide

1. **Load Data**: Click **`🌱 Load Seed Dataset`** in the top navigation bar to initialize the handwriting bank with 100 baseline synthetic digits.
2. **Draw & Label**: Draw any digit (`0`-`9`) on the 280x280 canvas. Tag your sample by pressing keys `0` through `9` on your keyboard or clicking the digit tag buttons.
3. **Train Live**: Click **`▶ Start Live Training`** in the right control panel. Observe the real-time weight connection animations, activation glows, backpropagation gradient streams, and decreasing loss curves.
4. **Inspect Neurons**: Hover or click any neuron in Hidden Layer 1, Hidden Layer 2, or Output Layer to view its composite 28x28 spatial feature filter.

---

## Architecture & Technical Stack

```
   [User Drawing]  --->  [28x28 Grayscale Downsampler]
                                  |
                                  v
[Input Tensor (784)]  --->  [Hidden 1 (64)]  --->  [Hidden 2 (32)]  --->  [Output (10)]
                                  |
                                  +---> [TensorFlow.js SGD/Adam Engine]
                                  |
                                  +---> [Canvas 2D Graph & Heatmap Renderer]
```

- **Core Runtime**: Vanilla JavaScript (ES6+ Modules)
- **Machine Learning Engine**: `@tensorflow/tfjs` (Hardware-accelerated WebGL / CPU backend)
- **Graphics & Rendering**: HTML5 Canvas 2D API for 60 FPS graph rendering
- **Build System & Dev Server**: Vite

---

## Getting Started

### Prerequisites
- **Node.js**: v18.0.0 or higher
- **npm**: v9.0.0 or higher

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/sudoaanish/Nascent.git
   cd Nascent
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the local development server:
   ```bash
   npm run dev
   ```
   Open your browser at `http://localhost:3000/`.

4. Build for production:
   ```bash
   npm run build
   ```
   Production assets are compiled into the `dist/` directory.

---

## License

Distributed under the [MIT License](LICENSE). See [LICENSE](LICENSE) for more information.

---

**Author**: [Aanish Farrukh (sudoaanish)](https://github.com/sudoaanish)


