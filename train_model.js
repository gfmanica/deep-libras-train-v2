// train_model.js
const fs = require("fs");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-node"); // registre backend nativo (se disponível)
const path = require("path");

const DATA_FILE = "./dataset.json";
const MODEL_DIR = "file://./model-tfjs";
const SEQ_LEN = 30;

async function loadDataset() {
  const raw = JSON.parse(fs.readFileSync(DATA_FILE));
  const { labels, X, y } = raw;
  // Convert to tensors
  const numExamples = X.length;
  const featureLen = X[0][0].length;
  // Build tensors shaped [numExamples, SEQ_LEN, featureLen]
  const Xflat = [];
  for (let i = 0; i < numExamples; i++) {
    for (let t = 0; t < SEQ_LEN; t++) {
      Xflat.push(...X[i][t]); // push featureLen numbers
    }
  }
  const Xtensor = tf.tensor3d(
    Xflat,
    [numExamples, SEQ_LEN, featureLen],
    "float32"
  );
  const ytensor = tf.tensor1d(y, "int32");
  const yOneHot = tf.oneHot(ytensor, labels.length);
  return { labels, Xtensor, yOneHot };
}

function buildModel(inputShape, numClasses) {
  const model = tf.sequential();

  // Example architecture: Conv1D -> BiLSTM -> Dense
  model.add(tf.layers.inputLayer({ inputShape })); // [SEQ_LEN, featureLen]

  model.add(
    tf.layers.conv1d({
      filters: 64,
      kernelSize: 3,
      strides: 1,
      activation: "relu",
      padding: "same",
    })
  );
  model.add(tf.layers.maxPooling1d({ poolSize: 2 }));

  model.add(
    tf.layers.bidirectional({
      layer: tf.layers.lstm({ units: 64, returnSequences: false }),
      mergeMode: "concat",
    })
  );

  model.add(tf.layers.dropout({ rate: 0.4 }));
  model.add(tf.layers.dense({ units: 128, activation: "relu" }));
  model.add(tf.layers.dense({ units: numClasses, activation: "softmax" }));

  model.compile({
    optimizer: tf.train.adam(1e-4),
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  model.summary();
  return model;
}

async function train() {
  const { labels, Xtensor, yOneHot } = await loadDataset();
  const numClasses = labels.length;
  const featureLen = Xtensor.shape[2];

  const model = buildModel([SEQ_LEN, featureLen], numClasses);

  // Split train/val
  const total = Xtensor.shape[0];
  const valSplit = 0.15;
  const history = await model.fit(Xtensor, yOneHot, {
    epochs: 40,
    batchSize: Math.min(16, Math.max(4, Math.floor(total / 10))),
    validationSplit: valSplit,
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        console.log(
          `Epoch ${epoch + 1}: loss=${logs.loss.toFixed(
            4
          )} val_loss=${logs.val_loss?.toFixed(4)} acc=${logs.acc?.toFixed(3)}`
        );
      },
    },
  });

  // Save model to filesystem in TFJS format (model.json + shards)
  await model.save(MODEL_DIR);
  console.log("Modelo salvo em ./model-tfjs (formato tfjs). Labels:", labels);

  // Save labels for use in inference
  fs.writeFileSync("./model-tfjs/labels.json", JSON.stringify(labels));
}

train().catch(console.error);
