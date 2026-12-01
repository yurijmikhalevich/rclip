//! CLIP image preprocessing for ViT-B-32-256/datacomp_s34b_b86k: trim the longer side to at most 4:3 → Resize(256x256,
//! bicubic) → RGB float32 [0, 1] → Normalize(CLIP mean/std) → CHW.
//!
//! open_clip crops the center square instead, which cuts off whatever is near the edges of wider photos.

use super::RgbImage;
use super::resample::{Filter, resize_cropped};

pub const IMAGE_SIZE: u32 = 256;
pub const TENSOR_LEN: usize = 3 * (IMAGE_SIZE * IMAGE_SIZE) as usize;

const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
/// The widest aspect ratio, the longer side over the shorter one, that is squashed into the square input whole. The
/// model was trained on parts of images between 3:4 and 4:3 squashed into a square, so up to this ratio, squashing
/// distorts no more than the model expects.
const MAX_ASPECT_RATIO: f64 = 4.0 / 3.0;

/// Appends the image's normalized `[3, 256, 256]` tensor to `output`.
pub fn preprocess_into(image: &RgbImage, output: &mut Vec<f32>) {
  let (width, height) = (f64::from(image.width), f64::from(image.height));
  // The shorter side becomes 256, and the longer one 256 times its excess over MAX_ASPECT_RATIO, so that the central
  // 256 of it hold the part of the image that is kept.
  let excess = (width.max(height) / width.min(height) / MAX_ASPECT_RATIO).max(1.0);
  let longer = (f64::from(IMAGE_SIZE) * excess).round() as u32;
  let (resized_width, resized_height) = if width < height { (IMAGE_SIZE, longer) } else { (longer, IMAGE_SIZE) };
  // Only the kept part is resized, so that images with extreme aspect ratios do not need memory for their whole
  // resized length.
  let crop = ((resized_width - IMAGE_SIZE) / 2, (resized_height - IMAGE_SIZE) / 2, IMAGE_SIZE, IMAGE_SIZE);
  let cropped = resize_cropped(image, resized_width, resized_height, crop, Filter::Bicubic);

  let start = output.len();
  output.resize(start + TENSOR_LEN, 0.0);
  let planes = &mut output[start..];
  let plane_len = (IMAGE_SIZE * IMAGE_SIZE) as usize;
  for (index, pixel) in cropped.pixels.as_chunks::<3>().0.iter().enumerate() {
    for channel in 0..3 {
      let value = f32::from(pixel[channel]) / 255.0;
      planes[channel * plane_len + index] = (value - MEAN[channel]) / STD[channel];
    }
  }
}

pub fn preprocess(image: &RgbImage) -> Vec<f32> {
  let mut output = Vec::with_capacity(TENSOR_LEN);
  preprocess_into(image, &mut output);
  output
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn produces_a_normalized_chw_tensor() {
    let image = RgbImage { width: 300, height: 200, pixels: [255, 0, 128].repeat(300 * 200) };
    let tensor = preprocess(&image);
    assert_eq!(tensor.len(), TENSOR_LEN);
    let plane = (IMAGE_SIZE * IMAGE_SIZE) as usize;
    assert!((tensor[0] - (1.0 - MEAN[0]) / STD[0]).abs() < 1e-6);
    assert!((tensor[plane] - (0.0 - MEAN[1]) / STD[1]).abs() < 1e-6);
    assert!((tensor[2 * plane + 5] - (128.0 / 255.0 - MEAN[2]) / STD[2]).abs() < 1e-6);
  }

  #[test]
  fn returns_the_model_input_for_any_size_and_aspect_ratio() {
    for (width, height) in [(512, 384), (384, 512), (1024, 768), (256, 256), (200, 100), (10, 20), (1000, 333)] {
      let image = RgbImage { width, height, pixels: vec![7; (width * height * 3) as usize] };
      assert_eq!(preprocess(&image).len(), TENSOR_LEN, "{width}x{height}");
    }
  }

  /// A black image with a red band from each end of its longer side to `outer` pixels from it, and a green one from
  /// `inner` to `inner + 40` pixels from it.
  fn banded(width: u32, height: u32, outer: u32, inner: u32) -> RgbImage {
    let longer = width.max(height);
    let color = move |position: u32| {
      let distance = position.min(longer - 1 - position);
      if distance < outer {
        [255, 0, 0]
      } else if (inner..inner + 40).contains(&distance) {
        [0, 255, 0]
      } else {
        [0, 0, 0]
      }
    };
    let pixels = (0..height).flat_map(|y| (0..width).flat_map(move |x| color(if width >= height { x } else { y })));
    RgbImage { width, height, pixels: pixels.collect() }
  }

  /// The red and green values, from 0 to 255, in the middle of the input's two ends along the image's longer side.
  fn ends(image: &RgbImage) -> [[f32; 2]; 2] {
    let tensor = preprocess(image);
    let (size, plane) = (IMAGE_SIZE as usize, (IMAGE_SIZE * IMAGE_SIZE) as usize);
    let ends = if image.width >= image.height {
      [(0, size / 2), (size - 1, size / 2)]
    } else {
      [(size / 2, 0), (size / 2, size - 1)]
    };
    ends.map(|(x, y)| {
      [0, 1].map(|channel| (tensor[channel * plane + y * size + x] * STD[channel] + MEAN[channel]) * 255.0)
    })
  }

  #[test]
  fn squashes_images_up_to_4_3_whole() {
    for (width, height) in [(400, 300), (300, 400), (300, 300)] {
      for [red, _] in ends(&banded(width, height, 20, 60)) {
        assert!(red > 200.0, "{width}x{height}: {red}");
      }
    }
  }

  #[test]
  fn trims_wider_images_to_their_central_4_3() {
    // A 16:9 image keeps its central 4:3, which starts about 80 pixels from each end of its 640.
    for (width, height) in [(640, 360), (360, 640)] {
      for [red, green] in ends(&banded(width, height, 70, 74)) {
        assert!(red < 30.0 && green > 200.0, "{width}x{height}: {red}, {green}");
      }
    }
  }

  #[test]
  fn handles_extreme_aspect_ratios_without_resizing_the_whole_image() {
    // Resized whole, these would be 256x19,200,000 and 19,200,000x256 pixels, about 15 GB each.
    for (width, height) in [(1, 100_000), (100_000, 1)] {
      let image = RgbImage { width, height, pixels: vec![7; (width * height * 3) as usize] };
      let tensor = preprocess(&image);
      assert!((tensor[0] - (7.0 / 255.0 - MEAN[0]) / STD[0]).abs() < 1e-6, "{width}x{height}");
    }
  }
}
