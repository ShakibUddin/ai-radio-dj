import fs from "fs/promises";
import path from "path";
import * as tf from "@tensorflow/tfjs";
import sharp from "sharp";

const DATASET_PATH = "./spectrograms";

const GENRES = [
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

async function loadImage(imagePath) {
  const { data, info } = await sharp(imagePath)
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const pixels = Float32Array.from(data, (value) => value / 255);

  return tf.tensor3d(pixels, [info.height, info.width, 1]);
}

async function loadDataset() {
  const samples = [];

  for (let genreIndex = 0; genreIndex < GENRES.length; genreIndex++) {
    const genre = GENRES[genreIndex];

    const genrePath = path.join(DATASET_PATH, genre);

    const files = await fs.readdir(genrePath);

    const imageFiles = files.filter((file) => file.endsWith(".png"));

    for (const file of imageFiles) {
      const imagePath = path.join(genrePath, file);

      const imageTensor = await loadImage(imagePath);

      samples.push({
        image: imageTensor,
        label: genreIndex,
      });
    }

    console.log(`Loaded ${genre}: ${imageFiles.length} images`);
  }

  // Shuffle the dataset
  samples.sort(() => Math.random() - 0.5);

  const images = samples.map((sample) => sample.image);

  const labels = samples.map((sample) => sample.label);

  const imageTensor = tf.stack(images);

  const labelTensor = tf.oneHot(tf.tensor1d(labels, "int32"), GENRES.length);

  const totalSamples = samples.length;

  const trainSize = Math.floor(totalSamples * 0.8);

  const trainImages = imageTensor.slice([0, 0, 0, 0], [trainSize, -1, -1, -1]);

  const trainLabels = labelTensor.slice([0, 0], [trainSize, -1]);

  const validationImages = imageTensor.slice(
    [trainSize, 0, 0, 0],
    [-1, -1, -1, -1]
  );

  const validationLabels = labelTensor.slice([trainSize, 0], [-1, -1]);

  return {
    trainImages,
    trainLabels,
    validationImages,
    validationLabels,
  };
}

const dataset = await loadDataset();

console.log("Training images:", dataset.trainImages.shape);

console.log("Training labels:", dataset.trainLabels.shape);

console.log("Validation images:", dataset.validationImages.shape);

console.log("Validation labels:", dataset.validationLabels.shape);
