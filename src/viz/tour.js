/**
 * Interactive Guided Onboarding Tour for Live Neural Network Visualizer
 * Box-Shadow Cutout Spotlight Architecture: 100% Unblurred, 100% Clickable Targets.
 */

export class GuidedTourManager {
  constructor() {
    this.currentStep = 0;
    this.steps = [
      {
        targetId: 'drawCanvas',
        title: '1. Draw & Bootstrap Handwriting',
        text: 'Draw any digit (0–9) on this canvas. Notice how it downsamples to 28x28 grayscale in the preview box below. Tag your drawing using keys 0–9 or the digit buttons!',
        placement: 'right'
      },
      {
        targetId: 'btnSeedData',
        title: '2. Instant Seed Dataset',
        text: 'Click "Load Seed Dataset" right now to populate 100 baseline synthetic digit samples (10 per class) so you can start training immediately!',
        placement: 'bottom-left'
      },
      {
        targetId: 'networkCanvas',
        title: '3. Neural Network Internals',
        text: 'This is the main neural graph visualizer! Watch connection lines change thickness and color (Lime = Positive weight, Red = Negative), neurons glow cyan on activation, and red gradient particles flow backward during backprop!',
        placement: 'top-center'
      },
      {
        targetId: 'receptiveCanvas',
        title: '4. 28x28 Receptive Field Heatmap',
        text: 'Hover or click any neuron in Hidden Layer 1, Hidden Layer 2, or Output Layer to inspect its composite 28x28 spatial feature filter on this heatmap!',
        placement: 'left'
      },
      {
        targetId: 'btnToggleTrain',
        title: '5. Start Live Training!',
        text: 'Click "Start Live Training" to launch the training loop. Watch the loss curve drop, accuracy rise towards 90%+, and weights animate in real time as the network learns your handwriting!',
        placement: 'left'
      }
    ];
  }

  init() {
    this.createOverlayElements();

    if (!localStorage.getItem('hasSeenNNTour_v1')) {
      setTimeout(() => this.startTour(), 600);
    }

    window.addEventListener('resize', () => {
      if (this.isOpen()) {
        this.updateStepPosition();
      }
    });
  }

  isOpen() {
    const card = document.getElementById('tourCard');
    return card && card.style.display !== 'none' && document.getElementById('tourSpotlight').style.display !== 'none';
  }

  createOverlayElements() {
    if (document.getElementById('tourSpotlight')) return;

    // Cutout Spotlight Frame (carves a hole around target using massive box-shadow)
    const spotlight = document.createElement('div');
    spotlight.id = 'tourSpotlight';
    spotlight.className = 'tour-spotlight';
    spotlight.style.display = 'none';

    // Tour Card Modal
    const card = document.createElement('div');
    card.id = 'tourCard';
    card.className = 'tour-card';
    card.style.display = 'none';

    card.innerHTML = `
      <div class="tour-header">
        <span class="tour-title" id="tourTitle">Welcome to Nascent</span>
        <button class="tour-close" id="tourCloseBtn" title="Close Tour">✕</button>
      </div>
      <div class="tour-body" id="tourText">
        Learn how to train a neural network live in your browser and inspect its internal weights and activations.
      </div>
      <div class="tour-footer">
        <div class="tour-steps-indicator" id="tourStepIndicator">Step 1 of 5</div>
        <div class="tour-nav-btns">
          <button class="btn btn-sm" id="tourPrevBtn">Back</button>
          <button class="btn btn-sm btn-primary" id="tourNextBtn">Next ➔</button>
        </div>
      </div>
    `;

    document.body.appendChild(spotlight);
    document.body.appendChild(card);

    document.getElementById('tourCloseBtn').addEventListener('click', (e) => {
      e.stopPropagation();
      this.endTour();
    });

    document.getElementById('tourPrevBtn').addEventListener('click', (e) => {
      e.stopPropagation();
      this.prevStep();
    });

    document.getElementById('tourNextBtn').addEventListener('click', (e) => {
      e.stopPropagation();
      this.nextStep();
    });
  }

  startTour() {
    this.currentStep = 0;
    document.getElementById('tourSpotlight').style.display = 'block';
    document.getElementById('tourCard').style.display = 'flex';
    this.showStep(0);
  }

  showStep(index) {
    if (index < 0 || index >= this.steps.length) return;

    this.currentStep = index;
    const step = this.steps[index];

    document.getElementById('tourTitle').innerText = step.title;
    document.getElementById('tourText').innerText = step.text;
    document.getElementById('tourStepIndicator').innerText = `Step ${index + 1} of ${this.steps.length}`;

    document.getElementById('tourPrevBtn').style.display = index === 0 ? 'none' : 'inline-block';
    document.getElementById('tourNextBtn').innerText = index === this.steps.length - 1 ? 'Finish 🎉' : 'Next ➔';

    this.updateStepPosition();
  }

  updateStepPosition() {
    const step = this.steps[this.currentStep];
    const targetEl = document.getElementById(step.targetId);
    const spotlight = document.getElementById('tourSpotlight');
    const card = document.getElementById('tourCard');

    if (!targetEl || !spotlight || !card) return;

    const rect = targetEl.getBoundingClientRect();
    const pad = 6;

    // Position Spotlight Box-Shadow around Target Element
    spotlight.style.top = `${rect.top - pad}px`;
    spotlight.style.left = `${rect.left - pad}px`;
    spotlight.style.width = `${rect.width + pad * 2}px`;
    spotlight.style.height = `${rect.height + pad * 2}px`;

    // Position Tour Card cleanly next to Target Element
    const cardWidth = 400;
    const cardHeight = 180;
    const winWidth = window.innerWidth;
    const winHeight = window.innerHeight;

    let top = 0;
    let left = 0;

    switch (step.placement) {
      case 'bottom-left':
        top = rect.bottom + 14;
        left = Math.max(20, rect.right - cardWidth);
        break;

      case 'right':
        top = Math.max(20, rect.top);
        left = rect.right + 20;
        if (left + cardWidth > winWidth - 20) {
          left = Math.max(20, rect.left - cardWidth - 20);
        }
        break;

      case 'left':
        top = Math.max(20, rect.top - 20);
        left = rect.left - cardWidth - 20;
        if (left < 20) {
          left = rect.right + 20;
        }
        break;

      case 'top-center':
        top = Math.max(70, rect.top + 30);
        left = (winWidth - cardWidth) / 2;
        break;

      default:
        top = (winHeight - cardHeight) / 2;
        left = (winWidth - cardWidth) / 2;
        break;
    }

    // Clamp inside viewport boundaries
    top = Math.max(20, Math.min(winHeight - cardHeight - 20, top));
    left = Math.max(20, Math.min(winWidth - cardWidth - 20, left));

    card.style.top = `${top}px`;
    card.style.left = `${left}px`;
  }

  nextStep() {
    if (this.currentStep < this.steps.length - 1) {
      this.showStep(this.currentStep + 1);
    } else {
      this.endTour();
    }
  }

  prevStep() {
    if (this.currentStep > 0) {
      this.showStep(this.currentStep - 1);
    }
  }

  endTour() {
    const spotlight = document.getElementById('tourSpotlight');
    const card = document.getElementById('tourCard');
    if (spotlight) spotlight.style.display = 'none';
    if (card) card.style.display = 'none';
    localStorage.setItem('hasSeenNNTour_v1', 'true');
  }
}
