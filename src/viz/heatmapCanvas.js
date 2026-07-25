/**
 * Heatmap Renderer for 28x28 Neuron Receptive Fields & Weight Matrices
 */

export class HeatmapRenderer {
  /**
   * Renders a 28x28 float array (weights or image pixels) onto a target canvas element
   */
  static render28x28(canvas, floatArray784, minVal = 0, maxVal = 1, colorScheme = 'grayscale') {
    if (!canvas || !floatArray784) return;

    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(28, 28);
    const range = (maxVal - minVal) || 1.0;

    for (let i = 0; i < 784; i++) {
      const val = floatArray784[i] || 0;
      const normalized = Math.min(1.0, Math.max(0.0, (val - minVal) / range));
      
      const pixelIdx = i * 4;

      if (colorScheme === 'weights') {
        // Red for negative weights, Lime Green for positive weights
        if (val >= 0) {
          imgData.data[pixelIdx + 0] = Math.round(203 * normalized); // R
          imgData.data[pixelIdx + 1] = Math.round(235 * normalized); // G
          imgData.data[pixelIdx + 2] = Math.round(112 * normalized); // B
        } else {
          imgData.data[pixelIdx + 0] = Math.round(244 * (1 - normalized)); // R
          imgData.data[pixelIdx + 1] = Math.round(63 * (1 - normalized));  // G
          imgData.data[pixelIdx + 2] = Math.round(94 * (1 - normalized));  // B
        }
        imgData.data[pixelIdx + 3] = 255; // Alpha
      } else {
        // Grayscale / Glow Cyan
        const intensity = Math.round(normalized * 255);
        imgData.data[pixelIdx + 0] = Math.round(intensity * 0.8);
        imgData.data[pixelIdx + 1] = intensity;
        imgData.data[pixelIdx + 2] = intensity;
        imgData.data[pixelIdx + 3] = 255;
      }
    }

    ctx.putImageData(imgData, 0, 0);
  }

  /**
   * Renders weight matrix between two layers (rows = inDim, cols = outDim)
   */
  static renderWeightMatrix(canvas, weights, shape) {
    if (!canvas || !weights || !shape) return;

    const [rows, cols] = shape;
    canvas.width = cols;
    canvas.height = Math.min(128, rows);

    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(cols, canvas.height);

    for (let r = 0; r < canvas.height; r++) {
      const actualRow = Math.floor((r / canvas.height) * rows);
      for (let c = 0; c < cols; c++) {
        const wVal = weights[actualRow * cols + c] || 0;
        const norm = Math.min(1.0, Math.max(0.0, (wVal + 1.0) / 2.0));
        
        const pIdx = (r * cols + c) * 4;
        if (wVal >= 0) {
          imgData.data[pIdx + 0] = Math.round(203 * norm);
          imgData.data[pIdx + 1] = Math.round(235 * norm);
          imgData.data[pIdx + 2] = Math.round(112 * norm);
        } else {
          imgData.data[pIdx + 0] = Math.round(244 * (1 - norm));
          imgData.data[pIdx + 1] = Math.round(63 * (1 - norm));
          imgData.data[pIdx + 2] = Math.round(94 * (1 - norm));
        }
        imgData.data[pIdx + 3] = 255;
      }
    }

    ctx.putImageData(imgData, 0, 0);
  }
}
