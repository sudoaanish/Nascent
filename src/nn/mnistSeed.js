/**
 * Generates synthetic digit samples (0-9) rendered onto 28x28 grayscale arrays.
 * Used for bootstrapping or seeding the model before user draws their own digits.
 */

export function generateSeedDataset(samplesPerDigit = 10) {
  const dataset = [];

  for (let digit = 0; digit <= 9; digit++) {
    for (let s = 0; s < samplesPerDigit; s++) {
      const data = generateSyntheticDigit(digit);
      dataset.push({
        data, // Float32Array of length 784 (values 0.0 to 1.0)
        label: digit,
        id: `seed_${digit}_${s}`
      });
    }
  }

  // Shuffle dataset
  for (let i = dataset.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [dataset[i], dataset[j]] = [dataset[j], dataset[i]];
  }

  return dataset;
}

function generateSyntheticDigit(digit) {
  const canvas = document.createElement('canvas');
  canvas.width = 28;
  canvas.height = 28;
  const ctx = canvas.getContext('2d');

  // Black background
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, 28, 28);

  // White stroke with random variations
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2.4 + (Math.random() * 0.6 - 0.3);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const offsetX = (Math.random() - 0.5) * 3;
  const offsetY = (Math.random() - 0.5) * 3;
  const scale = 0.85 + Math.random() * 0.15;

  ctx.save();
  ctx.translate(14 + offsetX, 14 + offsetY);
  ctx.scale(scale, scale);

  ctx.beginPath();
  switch (digit) {
    case 0:
      ctx.ellipse(0, 0, 7, 9, 0, 0, Math.PI * 2);
      break;
    case 1:
      ctx.moveTo(-1, -9);
      ctx.lineTo(0, -9);
      ctx.lineTo(0, 9);
      break;
    case 2:
      ctx.arc(0, -5, 6, Math.PI, 0, false);
      ctx.lineTo(-6, 8);
      ctx.lineTo(6, 8);
      break;
    case 3:
      ctx.arc(0, -4, 5, Math.PI, 0.2, false);
      ctx.arc(0, 4, 5.5, -0.2, Math.PI, false);
      break;
    case 4:
      ctx.moveTo(3, 8);
      ctx.lineTo(3, -9);
      ctx.lineTo(-7, 2);
      ctx.lineTo(7, 2);
      break;
    case 5:
      ctx.moveTo(5, -8);
      ctx.lineTo(-5, -8);
      ctx.lineTo(-5, -1);
      ctx.arc(0, 3, 5.5, -Math.PI * 0.7, Math.PI * 0.7, false);
      break;
    case 6:
      ctx.arc(0, 3, 6, 0, Math.PI * 2);
      ctx.moveTo(-6, 3);
      ctx.quadraticCurveTo(-4, -8, 4, -8);
      break;
    case 7:
      ctx.moveTo(-7, -8);
      ctx.lineTo(7, -8);
      ctx.lineTo(-2, 9);
      break;
    case 8:
      ctx.arc(0, -4, 4.5, 0, Math.PI * 2);
      ctx.arc(0, 4, 5.5, 0, Math.PI * 2);
      break;
    case 9:
      ctx.arc(0, -3, 5, 0, Math.PI * 2);
      ctx.moveTo(5, -3);
      ctx.quadraticCurveTo(4, 7, -3, 8);
      break;
  }
  ctx.stroke();
  ctx.restore();

  const imgData = ctx.getImageData(0, 0, 28, 28);
  const floatData = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    // Red channel (grayscale value 0..255 -> 0.0..1.0)
    let val = imgData.data[i * 4] / 255.0;
    // Add tiny Gaussian noise for variance
    val += (Math.random() - 0.5) * 0.03;
    floatData[i] = Math.min(1.0, Math.max(0.0, val));
  }

  return floatData;
}
