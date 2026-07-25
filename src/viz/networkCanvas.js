/**
 * Canvas 2D Interactive Neural Network Renderer
 * Visualizes Nodes, Connections, Weights, Activations, and Backprop Gradient Flow.
 */

export class NetworkCanvasRenderer {
  constructor(canvasElement, tooltipElement) {
    this.canvas = canvasElement;
    this.ctx = canvasElement.getContext('2d');
    this.tooltip = tooltipElement;

    this.topology = [784, 32, 16, 10];
    this.layersData = []; // [{ weights, shape, biases }]
    this.activations = null; // Array of Float32Arrays
    this.backpropParticles = []; // Array of flowing particles

    this.selectedNeuron = null; // { layerIdx, neuronIdx }
    this.hoveredItem = null; // { type: 'node'|'edge', data... }

    this.nodePositions = []; // Array of arrays of { x, y, radius, layerIdx, idx }
    this.dpr = window.devicePixelRatio || 1;

    this.setupResize();
  }

  setupResize() {
    const resize = () => {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      this.width = rect.width;
      this.height = rect.height;

      this.canvas.width = this.width * this.dpr;
      this.canvas.height = this.height * this.dpr;
      this.ctx.scale(this.dpr, this.dpr);

      this.computeNodePositions();
      this.render();
    };

    window.addEventListener('resize', resize);
    setTimeout(resize, 50);

    // Mouse interactive events
    this.canvas.addEventListener('mousemove', (e) => this.handleMouseMove(e));
    this.canvas.addEventListener('mouseleave', () => this.handleMouseLeave());
    this.canvas.addEventListener('click', (e) => this.handleClick(e));
  }

  setTopology(topology) {
    this.topology = topology;
    this.computeNodePositions();
    this.render();
  }

  updateData(layersData, activations = null) {
    this.layersData = layersData;
    if (activations) {
      this.activations = activations;
    }
    this.render();
  }

  triggerBackpropAnimation() {
    // Spawn backprop particles flowing from output layer to hidden layers to input
    if (this.nodePositions.length < 2) return;

    const numParticles = 25;
    for (let i = 0; i < numParticles; i++) {
      const startLayer = Math.floor(Math.random() * (this.nodePositions.length - 1)) + 1;
      const endLayer = startLayer - 1;

      const startNodes = this.nodePositions[startLayer];
      const endNodes = this.nodePositions[endLayer];

      if (startNodes.length && endNodes.length) {
        const startNode = startNodes[Math.floor(Math.random() * startNodes.length)];
        const endNode = endNodes[Math.floor(Math.random() * endNodes.length)];

        this.backpropParticles.push({
          x: startNode.x,
          y: startNode.y,
          startX: startNode.x,
          startY: startNode.y,
          targetX: endNode.x,
          targetY: endNode.y,
          progress: 0,
          speed: 0.03 + Math.random() * 0.04
        });
      }
    }
  }

  computeNodePositions() {
    this.nodePositions = [];
    if (!this.width || !this.height) return;

    const paddingLeft = 50;
    const paddingRight = 130;
    const paddingY = 40;
    const availableWidth = this.width - paddingLeft - paddingRight;
    const layerCount = this.topology.length;

    for (let l = 0; l < layerCount; l++) {
      const layerNodes = [];
      const count = this.topology[l];
      const x = paddingLeft + (l / (layerCount - 1)) * availableWidth;

      // Limit rendered visual nodes for large layers (e.g. 784 down to 24 visual nodes for neat display)
      const displayCount = l === 0 ? Math.min(24, count) : Math.min(32, count);
      const availableHeight = this.height - paddingY * 2;
      const spacingY = availableHeight / (displayCount + 1);

      const radius = l === 0 ? 4 : l === layerCount - 1 ? 12 : 7;

      for (let i = 0; i < displayCount; i++) {
        const y = paddingY + (i + 1) * spacingY;
        layerNodes.push({
          x,
          y,
          radius,
          layerIdx: l,
          idx: i,
          actualCount: count,
          displayCount
        });
      }
      this.nodePositions.push(layerNodes);
    }
  }

  render() {
    if (!this.ctx) return;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    // 1. Draw Connections (Weights)
    this.drawConnections(ctx);

    // 2. Draw Backprop Particles
    this.drawBackpropParticles(ctx);

    // 3. Draw Nodes (Neurons & Activations)
    this.drawNodes(ctx);

    // Continue particle animation loop if active
    if (this.backpropParticles.length > 0) {
      this.updateBackpropParticles();
      requestAnimationFrame(() => this.render());
    }
  }

  drawConnections(ctx) {
    if (!this.layersData || this.layersData.length === 0) return;

    for (let l = 0; l < this.nodePositions.length - 1; l++) {
      const currNodes = this.nodePositions[l];
      const nextNodes = this.nodePositions[l + 1];
      const layerWeightData = this.layersData[l];

      if (!layerWeightData) continue;
      const { weights, shape } = layerWeightData; // shape [in, out]

      const inDim = shape[0];
      const outDim = shape[1];

      for (let i = 0; i < currNodes.length; i++) {
        const n1 = currNodes[i];
        // Map displayed node index to actual weight index
        const wInIdx = Math.floor((n1.idx / n1.displayCount) * inDim);

        for (let j = 0; j < nextNodes.length; j++) {
          const n2 = nextNodes[j];
          const wOutIdx = Math.floor((n2.idx / n2.displayCount) * outDim);

          const wVal = weights[wInIdx * outDim + wOutIdx] || 0;
          const absW = Math.abs(wVal);

          // Skip drawing extremely weak connections to keep visual rendering fast & clean
          if (absW < 0.08) continue;

          ctx.beginPath();
          ctx.moveTo(n1.x, n1.y);
          ctx.lineTo(n2.x, n2.y);

          const isHovered = this.hoveredItem &&
            ((this.hoveredItem.layerIdx === l && this.hoveredItem.idx === i) ||
             (this.hoveredItem.layerIdx === l + 1 && this.hoveredItem.idx === j));

          const alpha = isHovered ? Math.min(1.0, absW * 1.5) : Math.min(0.65, absW * 0.4);
          const strokeWidth = isHovered ? Math.min(3.5, absW * 3 + 1) : Math.min(2.0, absW * 1.8 + 0.3);

          if (wVal > 0) {
            ctx.strokeStyle = `rgba(203, 235, 112, ${alpha})`; // Lime green for positive weight
          } else {
            ctx.strokeStyle = `rgba(244, 63, 94, ${alpha})`; // Rose red for negative weight
          }

          ctx.lineWidth = strokeWidth;
          ctx.stroke();
        }
      }
    }
  }

  drawNodes(ctx) {
    for (let l = 0; l < this.nodePositions.length; l++) {
      const layerNodes = this.nodePositions[l];
      const layerAct = this.activations ? this.activations[l] : null;

      for (let i = 0; i < layerNodes.length; i++) {
        const node = layerNodes[i];

        let actVal = 0;
        if (layerAct) {
          const actIdx = Math.floor((node.idx / node.displayCount) * layerAct.length);
          actVal = layerAct[actIdx] || 0;
        }

        const isSelected = this.selectedNeuron &&
          this.selectedNeuron.layerIdx === l &&
          this.selectedNeuron.neuronIdx === i;

        const isHovered = this.hoveredItem &&
          this.hoveredItem.layerIdx === l &&
          this.hoveredItem.idx === i;

        // Draw Node Background Circle
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);

        // Fill based on activation
        if (actVal > 0.05) {
          const glowAlpha = Math.min(1.0, actVal);
          ctx.fillStyle = `rgba(56, 189, 248, ${glowAlpha})`; // Cyan activation glow
        } else {
          ctx.fillStyle = '#121d16';
        }
        ctx.fill();

        // Node Outer Ring
        ctx.lineWidth = isSelected || isHovered ? 2.5 : 1.5;
        if (isSelected) {
          ctx.strokeStyle = '#cbeb70';
        } else if (isHovered) {
          ctx.strokeStyle = '#38bdf8';
        } else {
          ctx.strokeStyle = '#34523d';
        }
        ctx.stroke();

        // Label for Output Layer Neurons (0..9)
        if (l === this.nodePositions.length - 1) {
          ctx.font = 'bold 12px "JetBrains Mono", monospace';
          ctx.fillStyle = actVal > 0.4 ? '#cbeb70' : '#8ba393';
          ctx.textAlign = 'left';
          ctx.fillText(`Digit ${node.idx} (${(actVal * 100).toFixed(0)}%)`, node.x + 16, node.y + 4);
        }
      }
    }
  }

  drawBackpropParticles(ctx) {
    for (let p of this.backpropParticles) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fillStyle = '#f43f5e'; // Rose particle glow
      ctx.shadowColor = '#f43f5e';
      ctx.shadowBlur = 8;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  updateBackpropParticles() {
    for (let i = this.backpropParticles.length - 1; i >= 0; i--) {
      const p = this.backpropParticles[i];
      p.progress += p.speed;

      p.x = p.startX + (p.targetX - p.startX) * p.progress;
      p.y = p.startY + (p.targetY - p.startY) * p.progress;

      if (p.progress >= 1.0) {
        this.backpropParticles.splice(i, 1);
      }
    }
  }

  handleMouseMove(e) {
    const rect = this.canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let found = null;
    for (let l = 0; l < this.nodePositions.length; l++) {
      for (let n of this.nodePositions[l]) {
        const dx = mx - n.x;
        const dy = my - n.y;
        if (dx * dx + dy * dy <= (n.radius + 4) * (n.radius + 4)) {
          found = n;
          break;
        }
      }
      if (found) break;
    }

    this.hoveredItem = found;

    if (found) {
      const actVal = this.activations && this.activations[found.layerIdx] ?
        this.activations[found.layerIdx][found.idx] : 0;
      
      const layerName = found.layerIdx === 0 ? 'Input Layer' :
        found.layerIdx === this.topology.length - 1 ? 'Output Layer' :
        `Hidden Layer ${found.layerIdx}`;

      this.tooltip.style.display = 'block';
      this.tooltip.innerHTML = `
        <div style="font-weight:bold;color:#cbeb70;">${layerName}</div>
        <div>Neuron #${found.idx}</div>
        <div>Activation: <span style="color:#38bdf8">${(actVal * 100).toFixed(1)}%</span></div>
        <div style="font-size:0.7rem;color:#8ba393;margin-top:2px;">Receptive field preview active</div>
      `;

      // Smart flip: measure tooltip dimensions & flip to left if near right margin
      const ttWidth = this.tooltip.offsetWidth || 160;
      const ttHeight = this.tooltip.offsetHeight || 80;

      let posX = mx + 15;
      if (mx + ttWidth + 20 > rect.width || found.layerIdx === this.topology.length - 1) {
        posX = mx - ttWidth - 15;
      }

      let posY = my - 10;
      if (posY + ttHeight > rect.height) {
        posY = rect.height - ttHeight - 10;
      }
      if (posY < 10) posY = 10;

      this.tooltip.style.left = `${Math.max(10, posX)}px`;
      this.tooltip.style.top = `${posY}px`;

      // Also auto-preview on hover
      if (this.onSelectNeuronCb) {
        this.onSelectNeuronCb({
          layerIdx: found.layerIdx,
          neuronIdx: found.idx
        });
      }
    } else {
      this.tooltip.style.display = 'none';
    }

    this.render();
  }

  handleMouseLeave() {
    this.hoveredItem = null;
    this.tooltip.style.display = 'none';
    this.render();
  }

  handleClick(e) {
    if (this.hoveredItem) {
      this.selectedNeuron = {
        layerIdx: this.hoveredItem.layerIdx,
        neuronIdx: this.hoveredItem.idx
      };
      this.render();

      if (this.onSelectNeuronCb) {
        this.onSelectNeuronCb(this.selectedNeuron);
      }
    }
  }

  onSelectNeuron(callback) {
    this.onSelectNeuronCb = callback;
  }
}
