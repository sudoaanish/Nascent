/**
 * TensorFlow.js Neural Network Model Wrapper
 * Custom MLP architecture supporting real-time internal inspection of weights,
 * biases, activations, and gradient backpropagation.
 */

import * as tf from '@tensorflow/tfjs';

export class LiveNeuralNetwork {
  constructor(topology = [784, 32, 16, 10]) {
    this.topology = topology;
    this.model = null;
    this.optimizer = null;
    this.learningRate = 0.03;
    this.optimizerType = 'adam';
    this.buildModel();
  }

  buildModel() {
    if (this.model) {
      this.model.dispose();
    }

    const model = tf.sequential();

    // Layer 1: Hidden 1
    model.add(tf.layers.dense({
      units: this.topology[1],
      inputShape: [this.topology[0]],
      activation: 'relu',
      kernelInitializer: 'glorotUniform'
    }));

    // Layer 2: Hidden 2 (if specified)
    if (this.topology.length > 3) {
      model.add(tf.layers.dense({
        units: this.topology[2],
        activation: 'relu',
        kernelInitializer: 'glorotUniform'
      }));
    }

    // Output Layer
    model.add(tf.layers.dense({
      units: this.topology[this.topology.length - 1],
      activation: 'softmax',
      kernelInitializer: 'glorotUniform'
    }));

    this.model = model;
    this.updateOptimizer();
  }

  setTopology(topology) {
    this.topology = topology;
    this.buildModel();
  }

  setHyperparams(learningRate, optimizerType) {
    this.learningRate = learningRate;
    this.optimizerType = optimizerType;
    this.updateOptimizer();
  }

  updateOptimizer() {
    if (this.optimizerType === 'adam') {
      this.optimizer = tf.train.adam(this.learningRate);
    } else {
      this.optimizer = tf.train.sgd(this.learningRate);
    }

    this.model.compile({
      optimizer: this.optimizer,
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });
  }

  resetWeights() {
    this.buildModel();
  }

  /**
   * Forward pass: computes class probabilities and extracts all intermediate layer activations
   */
  predictAndInspect(float32Array784) {
    return tf.tidy(() => {
      const inputTensor = tf.tensor2d([Array.from(float32Array784)], [1, 784]);
      
      const activations = [float32Array784];
      let currentOutput = inputTensor;

      for (let i = 0; i < this.model.layers.length; i++) {
        currentOutput = this.model.layers[i].apply(currentOutput);
        const actData = currentOutput.dataSync();
        activations.push(new Float32Array(actData));
      }

      const probs = activations[activations.length - 1];
      return {
        probabilities: Array.from(probs),
        activations // Array of Float32Arrays for each layer
      };
    });
  }

  /**
   * Executes 1 single step / epoch of training on the dataset and returns metrics + updated weights
   */
  async trainStep(datasetBatch) {
    if (!datasetBatch || !datasetBatch.xs) return null;

    const history = await this.model.fit(datasetBatch.xs, datasetBatch.ys, {
      epochs: 1,
      batchSize: datasetBatch.xs.shape[0],
      shuffle: true
    });

    const loss = history.history.loss[0];
    const acc = history.history.acc ? history.history.acc[0] : 0;

    // Clean up temporary batch tensors
    datasetBatch.xs.dispose();
    datasetBatch.ys.dispose();

    return { loss, acc };
  }

  /**
   * Extracts current weights (W) and biases (b) for visualization
   */
  getWeightsAndBiases() {
    return tf.tidy(() => {
      const layersData = [];

      for (let i = 0; i < this.model.layers.length; i++) {
        const weights = this.model.layers[i].getWeights();
        const wTensor = weights[0]; // [in, out]
        const bTensor = weights[1]; // [out]

        const wShape = wTensor.shape;
        const wData = wTensor.dataSync();
        const bData = bTensor.dataSync();

        layersData.push({
          weights: wData,
          shape: wShape,
          biases: bData
        });
      }

      return layersData;
    });
  }
}
