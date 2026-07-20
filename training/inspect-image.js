import sharp from "sharp";

const imagePath = "./spectrograms/blues/blues.00000.png";

const { data, info } = await sharp(imagePath)
  .greyscale()
  .raw()
  .toBuffer({ resolveWithObject: true });

console.log("Width:", info.width);
console.log("Height:", info.height);
console.log("Channels:", info.channels);
console.log("Total pixels:", data.length);

console.log("First 20 pixel values:");
console.log(Array.from(data.slice(0, 20)));
