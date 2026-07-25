/**
 * Dataset management module for storing user-drawn and seed digit samples.
 */

import { generateSeedDataset } from './mnistSeed.js';

export class HandwritingDataset {
  constructor() {
    this.samples = []; // Array of { id, data: Float32Array(784), label: number, isUserDrawn: boolean }
    this.listeners = [];
  }

  addSample(float32Array784, label, isUserDrawn = true) {
    const sample = {
      id: 'samp_' + Date.now() + '_' + Math.random().toString(36).substr(2, 4),
      data: new Float32Array(float32Array784),
      label: parseInt(label, 10),
      isUserDrawn
    };
    this.samples.push(sample);
    this.notify();
    return sample;
  }

  loadSeedData(samplesPerDigit = 10) {
    const seeds = generateSeedDataset(samplesPerDigit);
    seeds.forEach(s => {
      this.samples.push({
        id: s.id,
        data: s.data,
        label: s.label,
        isUserDrawn: false
      });
    });
    this.notify();
  }

  clear() {
    this.samples = [];
    this.notify();
  }

  clearUserSamples() {
    this.samples = this.samples.filter(s => !s.isUserDrawn);
    this.notify();
  }

  getCountsPerClass() {
    const counts = new Array(10).fill(0);
    this.samples.forEach(s => {
      if (s.label >= 0 && s.label <= 9) {
        counts[s.label]++;
      }
    });
    return counts;
  }

  getTotalCount() {
    return this.samples.length;
  }

  getUserCount() {
    return this.samples.filter(s => s.isUserDrawn).length;
  }

  /**
   * Returns dataset formatted as Tensors for TF.js training.
   * Also optionally applies simple data augmentation (slight shifts/rotations).
   */
  getBatch(tf, batchSize = 32, augment = true) {
    if (this.samples.length === 0) return null;

    const xs = [];
    const ys = [];

    // Random sample selection
    for (let i = 0; i < batchSize; i++) {
      const idx = Math.floor(Math.random() * this.samples.length);
      const sample = this.samples[idx];

      let data = sample.data;
      if (augment && Math.random() > 0.5) {
        data = augmentImage(data);
      }

      xs.push(Array.from(data));
      ys.push(sample.label);
    }

    const xTensor = tf.tensor2d(xs, [batchSize, 784]);
    const yTensor = tf.oneHot(tf.tensor1d(ys, 'int32'), 10);

    return { xs: xTensor, ys: yTensor };
  }

  /**
   * Returns all dataset samples as full Tensors for evaluation
   */
  getFullTensors(tf) {
    if (this.samples.length === 0) return null;

    const xs = this.samples.map(s => Array.from(s.data));
    const ys = this.samples.map(s => s.label);

    const xTensor = tf.tensor2d(xs, [xs.length, 784]);
    const yTensor = tf.oneHot(tf.tensor1d(ys, 'int32'), 10);

    return { xs: xTensor, ys: yTensor };
  }

  onChange(callback) {
    this.listeners.push(callback);
  }

  notify() {
    const counts = this.getCountsPerClass();
    const total = this.getTotalCount();
    this.listeners.forEach(fn => fn({ counts, total, samples: this.samples }));
  }
}

/**
 * Simple data augmentation: slight 1-px spatial translation or random noise
 */
function augmentImage(arr784) {
  const result = new Float32Array(784);
  const shiftX = Math.floor((Math.random() - 0.5) * 3); // -1, 0, or +1
  const shiftY = Math.floor((Math.random() - 0.5) * 3);

  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const newX = x + shiftX;
      const newY = y + shiftY;
      if (newX >= 0 && newX < 28 && newY >= 0 && newY < 28) {
        result[newY * 28 + newX] = arr784[y * 28 + x];
      }
    }
  }
  return result;
}
