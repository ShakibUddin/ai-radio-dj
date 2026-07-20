import * as tf from "@tensorflow/tfjs";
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
    strides: 2,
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
    strides: 2,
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
  optimizer: tf.train.adam(0.001),
  loss: "categoricalCrossentropy",
  metrics: ["accuracy"],
});

model.summary();
