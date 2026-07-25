/**
 * Canvas Chart Engine for Real-Time Loss Curves, Accuracy, & Confusion Matrix
 */

export class PerformanceCharts {
  constructor(chartCanvas, confusionCanvas = null) {
    this.chartCanvas = chartCanvas;
    this.chartCtx = chartCanvas ? chartCanvas.getContext('2d') : null;
    this.confusionCanvas = confusionCanvas;
    this.confusionCtx = confusionCanvas ? confusionCanvas.getContext('2d') : null;

    this.lossHistory = [];
    this.accHistory = [];

    this.dpr = window.devicePixelRatio || 1;
    this.setupCanvas();
  }

  setupCanvas() {
    if (!this.chartCanvas) return;
    const rect = this.chartCanvas.parentElement.getBoundingClientRect();
    this.chartCanvas.width = rect.width * this.dpr;
    this.chartCanvas.height = rect.height * this.dpr;
    this.chartCtx.scale(this.dpr, this.dpr);
    this.width = rect.width;
    this.height = rect.height;
  }

  addMetric(loss, acc) {
    this.lossHistory.push(loss);
    this.accHistory.push(acc);

    // Keep last 100 epoch history
    if (this.lossHistory.length > 100) {
      this.lossHistory.shift();
      this.accHistory.shift();
    }

    this.renderChart();
  }

  reset() {
    this.lossHistory = [];
    this.accHistory = [];
    this.renderChart();
  }

  renderChart() {
    if (!this.chartCtx) return;

    const ctx = this.chartCtx;
    const w = this.width;
    const h = this.height;

    ctx.clearRect(0, 0, w, h);

    if (this.lossHistory.length < 2) {
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillStyle = '#5c7365';
      ctx.textAlign = 'center';
      ctx.fillText('Waiting for training execution...', w / 2, h / 2);
      return;
    }

    const padding = 24;
    const graphW = w - padding * 2;
    const graphH = h - padding * 2;

    // Grid lines
    ctx.strokeStyle = '#18271e';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let y = padding; y <= h - padding; y += graphH / 4) {
      ctx.moveTo(padding, y);
      ctx.lineTo(w - padding, y);
    }
    ctx.stroke();

    const maxLoss = Math.max(2.5, Math.max(...this.lossHistory));
    const stepX = graphW / (this.lossHistory.length - 1);

    // Draw Loss Curve (Rose Red)
    ctx.beginPath();
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2;

    for (let i = 0; i < this.lossHistory.length; i++) {
      const x = padding + i * stepX;
      const normLoss = Math.min(1.0, this.lossHistory[i] / maxLoss);
      const y = h - padding - normLoss * graphH;

      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Draw Accuracy Curve (Electric Lime)
    ctx.beginPath();
    ctx.strokeStyle = '#cbeb70';
    ctx.lineWidth = 2;

    for (let i = 0; i < this.accHistory.length; i++) {
      const x = padding + i * stepX;
      const normAcc = Math.min(1.0, Math.max(0.0, this.accHistory[i]));
      const y = h - padding - normAcc * graphH;

      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Labels & Legend
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#f43f5e';
    ctx.textAlign = 'left';
    ctx.fillText(`Loss: ${this.lossHistory[this.lossHistory.length - 1].toFixed(3)}`, padding, 14);

    ctx.fillStyle = '#cbeb70';
    ctx.textAlign = 'right';
    ctx.fillText(`Acc: ${(this.accHistory[this.accHistory.length - 1] * 100).toFixed(1)}%`, w - padding, 14);
  }
}
