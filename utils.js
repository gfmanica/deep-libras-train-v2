// utils.js
const fs = require("fs");

function ensureDir(path) {
  if (!fs.existsSync(path)) fs.mkdirSync(path, { recursive: true });
}

// Normaliza landmarks: centeriza pela cintura (pose[0] = hip center approximado) e escala por torso length
// landmarks: array [{x,y,z}] ou null placeholders
function normalizeLandmarks(poseLandmarks, leftHand, rightHand) {
  // poseLandmarks: 33 landmarks typical; hands: 21 each (can be null)
  // We'll compute center = midpoint between left_hip (24) and right_hip (23) if available else first pose point
  if (!poseLandmarks || poseLandmarks.length === 0) {
    // fallback zero vector
    return [];
  }

  const leftHip = poseLandmarks[23];
  const rightHip = poseLandmarks[24];
  const leftShoulder = poseLandmarks[11];
  const rightShoulder = poseLandmarks[12];

  const center = {
    x: ((leftHip?.x || 0) + (rightHip?.x || 0)) / 2,
    y: ((leftHip?.y || 0) + (rightHip?.y || 0)) / 2,
    z: ((leftHip?.z || 0) + (rightHip?.z || 0)) / 2,
  };

  // torso length approx distance between mid-hips and mid-shoulders
  const midShoulder = {
    x: ((leftShoulder?.x || 0) + (rightShoulder?.x || 0)) / 2,
    y: ((leftShoulder?.y || 0) + (rightShoulder?.y || 0)) / 2,
    z: ((leftShoulder?.z || 0) + (rightShoulder?.z || 0)) / 2,
  };

  const dx = midShoulder.x - center.x;
  const dy = midShoulder.y - center.y;
  const dz = midShoulder.z - center.z;
  let torsoLen = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (!isFinite(torsoLen) || torsoLen === 0) torsoLen = 1.0;

  // Flatten all landmarks into single vector in fixed order: pose(33)*3 + leftHand(21)*3 + rightHand(21)*3
  const flatten = [];

  const pushPoint = (p) => {
    if (!p) {
      flatten.push(0, 0, 0);
      return;
    }
    // center & scale
    flatten.push(
      (p.x - center.x) / torsoLen,
      (p.y - center.y) / torsoLen,
      (p.z - center.z) / torsoLen
    );
  };

  for (let i = 0; i < poseLandmarks.length; i++) pushPoint(poseLandmarks[i]);

  // left hand
  if (leftHand && leftHand.length > 0) {
    for (let i = 0; i < 21; i++) pushPoint(leftHand[i]);
  } else {
    for (let i = 0; i < 21; i++) pushPoint(null);
  }

  // right hand
  if (rightHand && rightHand.length > 0) {
    for (let i = 0; i < 21; i++) pushPoint(rightHand[i]);
  } else {
    for (let i = 0; i < 21; i++) pushPoint(null);
  }

  return flatten; // length = (33 + 21 + 21) * 3 = 75*3 = 225
}

function padOrTruncateSequence(seq, SEQ_LEN, featureLen) {
  // seq: array of feature vectors (length <= SEQ_LEN)
  // returns array of length SEQ_LEN of arrays length featureLen
  const out = [];
  if (seq.length >= SEQ_LEN) {
    // sample evenly to SEQ_LEN
    const step = (seq.length - 1) / (SEQ_LEN - 1);
    for (let i = 0; i < SEQ_LEN; i++) {
      const idx = Math.round(i * step);
      out.push(seq[idx]);
    }
    return out;
  } else {
    // pad with zeros at the end
    for (let i = 0; i < seq.length; i++) out.push(seq[i]);
    const zero = Array(featureLen).fill(0);
    while (out.length < SEQ_LEN) out.push(zero);
    return out;
  }
}

module.exports = { ensureDir, normalizeLandmarks, padOrTruncateSequence };
