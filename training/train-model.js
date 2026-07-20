import * as tf from "@tensorflow/tfjs";
import fs from "fs";
import path from "path";
import sharp from "sharp";

const DATASET_PATH = "./spectrograms";

const genres = [
  "blues",
  "classical",
  "country",
  "disco",
  "hiphop",
  "jazz",
  "metal",
  "pop",
  "reggae",
  "rock",
];

const images = [];
const labels = [];

for (let label = 0; label < genres.length; label++) {
  const genre = genres[label];

  const genrePath = path.join(DATASET_PATH, genre);

  const files = fs
    .readdirSync(genrePath)
    .filter((file) => file.endsWith(".png"));

  console.log(`${genre}: ${files.length} images`);

  for (const file of files) {
    const filePath = path.join(genrePath, file);

    const { data, info } = await sharp(filePath)
      .grayscale()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const imageTensor = tf
      .tensor(Array.from(data), [info.height, info.width, 1])
      .div(255.0);

    images.push(imageTensor);
    labels.push(label);
  }
}

console.log("All images loaded");

const xs = tf.stack(images);
const ys = tf.tensor1d(labels, "float32");

console.log("Images shape:", xs.shape);
console.log("Labels shape:", ys.shape);

const model = tf.sequential();

model.add(
  tf.layers.conv2d({
    inputShape: [513, 1290, 1],
    filters: 16,
    kernelSize: 3,
    activation: "relu",
  })
);

model.add(
  tf.layers.maxPooling2d({
    poolSize: 2,
  })
);

model.add(
  tf.layers.conv2d({
    filters: 32,
    kernelSize: 3,
    activation: "relu",
  })
);

model.add(
  tf.layers.maxPooling2d({
    poolSize: 2,
  })
);

model.add(
  tf.layers.conv2d({
    filters: 64,
    kernelSize: 3,
    activation: "relu",
  })
);

model.add(tf.layers.globalAveragePooling2d({}));

model.add(
  tf.layers.dense({
    units: 10,
    activation: "softmax",
  })
);

model.compile({
  optimizer: "adam",
  loss: "sparseCategoricalCrossentropy",
  metrics: ["accuracy"],
});

const history = await model.fit(xs, ys, {
  epochs: 10,
  batchSize: 16,
  validationSplit: 0.2,
  shuffle: true,

  callbacks: {
    onEpochEnd: (epoch, logs) => {
      console.log(
        `Epoch ${epoch + 1}: ` +
          `loss=${logs.loss.toFixed(4)}, ` +
          `accuracy=${logs.acc.toFixed(4)}, ` +
          `val_accuracy=${logs.val_acc.toFixed(4)}`
      );
    },
  },
});
