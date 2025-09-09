// build_dataset.js
const fs = require("fs");
const path = require("path");
const glob = require("glob");
const { normalizeLandmarks, padOrTruncateSequence } = require("./utils");

const RAW_DIR = "./raw_landmarks";
const OUT_FILE = "./dataset.json";
const SEQ_LEN = 30; // comprimento fixo de sequência
let labels = [];

function inferLabels() {
  labels = fs
    .readdirSync(RAW_DIR)
    .filter((f) => fs.statSync(path.join(RAW_DIR, f)).isDirectory());
  console.log("Labels:", labels);
}

function processAll() {
  const X = [];
  const y = [];

  inferLabels();

  for (let i = 0; i < labels.length; i++) {
    const lab = labels[i];
    const files = glob.sync(path.join(RAW_DIR, lab, "*.json"));
    for (let f of files) {
      const raw = JSON.parse(fs.readFileSync(f));
      // raw is array of frames: [{pose, leftHand, rightHand}, ...]
      const seqFeatures = raw.map((frame) =>
        normalizeLandmarks(frame.pose, frame.leftHand, frame.rightHand)
      );
      // feature length:
      const featureLen = seqFeatures[0]?.length || (33 + 21 + 21) * 3;
      const seqFixed = padOrTruncateSequence(seqFeatures, SEQ_LEN, featureLen);
      X.push(seqFixed); // shape: [SEQ_LEN, featureLen]
      y.push(i);
    }
  }

  // Save dataset
  fs.writeFileSync(OUT_FILE, JSON.stringify({ labels, X, y }));
  console.log("Dataset salvo em", OUT_FILE, "exemplos:", X.length);
}

processAll();
