// extract_frames_and_landmarks.js
const fs = require("fs");
const path = require("path");
const ffmpeg = require("fluent-ffmpeg");
const { createCanvas, loadImage } = require("canvas");
const glob = require("glob");
const { Holistic } = require("@mediapipe/holistic"); // package provides browser API; works with node+canvas
const { ensureDir } = require("./utils");

const DATASET_DIR = "./dataset";
const RAW_DIR = "./raw_landmarks";
const FRAMES_DIR = "./tmp_frames";
const FPS_SAMPLING = 10; // frames per second to sample for landmarks (tune as needed)

ensureDir(RAW_DIR);
ensureDir(FRAMES_DIR);

async function extractFrames(videoPath, outDir, fps = 10) {
  ensureDir(outDir);
  return new Promise((resolve, reject) => {
    ffmpeg(videoPath)
      .outputOptions(["-vf", `fps=${fps}`, "-qscale:v", "2"])
      .output(path.join(outDir, "frame-%05d.png"))
      .on("end", () => resolve())
      .on("error", (err) => reject(err))
      .run();
  });
}

// Helper: run mediapipe holistic on an image (node-canvas Image)
function setupHolistic() {
  const holistic = new Holistic({
    locateFile: (file) => {
      // default will fetch the wasm/wasm_browser_bindings, but in npm packages it tries to load from module path
      return `@mediapipe/holistic/${file}`;
    },
  });

  holistic.setOptions({
    modelComplexity: 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    smoothSegmentation: false,
    refineFaceLandmarks: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  return holistic;
}

async function processImageWithHolistic(holistic, imgCanvas) {
  // Holistic JS expects Video/Image on browser; in node we emulate by creating ImageBitmapLike:
  // The @mediapipe JS solutions accept an HTMLCanvasElement or ImageBitmap when calling send({image: canvas})
  return new Promise((resolve) => {
    holistic.onResults((results) => {
      // results.poseLandmarks, results.leftHandLandmarks, results.rightHandLandmarks
      resolve(results);
    });

    // call send with the canvas
    holistic.send({ image: imgCanvas });
  });
}

async function processVideo(videoPath, label) {
  const videoName = path.basename(videoPath, path.extname(videoPath));
  const tmpOut = path.join(FRAMES_DIR, `${label}_${videoName}`);
  if (fs.existsSync(path.join(RAW_DIR, label, `${videoName}.json`))) {
    console.log("Já processado:", videoName);
    return;
  }
  ensureDir(tmpOut);
  console.log("Extraindo frames de", videoPath);
  await extractFrames(videoPath, tmpOut, FPS_SAMPLING);

  const files = fs
    .readdirSync(tmpOut)
    .filter((f) => f.endsWith(".png"))
    .sort();
  console.log("Frames extraídos:", files.length);

  // start Mediapipe Holistic
  const holistic = setupHolistic();

  const resultsPerFrame = [];

  for (let f of files) {
    const imgPath = path.join(tmpOut, f);
    const img = await loadImage(imgPath);
    const canvas = createCanvas(img.width, img.height);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, img.width, img.height);

    const results = await processImageWithHolistic(holistic, canvas);
    // pick only pose and hands
    resultsPerFrame.push({
      pose: results.poseLandmarks || [],
      leftHand: results.leftHandLandmarks || [],
      rightHand: results.rightHandLandmarks || [],
    });
  }

  // save
  ensureDir(path.join(RAW_DIR, label));
  fs.writeFileSync(
    path.join(RAW_DIR, label, `${videoName}.json`),
    JSON.stringify(resultsPerFrame)
  );
  console.log("Salvo", path.join(RAW_DIR, label, `${videoName}.json`));
}

async function main() {
  const labels = fs
    .readdirSync(DATASET_DIR)
    .filter((f) => fs.statSync(path.join(DATASET_DIR, f)).isDirectory());

  for (let label of labels) {
    const vids = glob.sync(
      path.join(DATASET_DIR, label, "*.{mp4,avi,mov,mkv}")
    );
    for (let v of vids) {
      try {
        await processVideo(v, label);
      } catch (err) {
        console.error("Erro processando", v, err);
      }
    }
  }
  console.log("Extração completa.");
}

main();
