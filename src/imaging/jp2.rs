//! JPEG 2000 decoding with hayro-jpeg2000, a memory-safe decoder written in Rust.

use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};

use super::{ImageError, RgbImage, check_pixel_limit};

const JP2_SIGNATURE: &[u8] = b"\x00\x00\x00\x0cjP  \r\n\x87\n";
const J2K_SIGNATURE: &[u8] = b"\xff\x4f\xff\x51";

pub fn is_jp2(data: &[u8]) -> bool {
  data.starts_with(JP2_SIGNATURE) || data.starts_with(J2K_SIGNATURE)
}

/// `min_side` lets the decoder skip resolution levels, each of which halves the image, as long as the shortest
/// side stays at least that long.
pub fn decode(data: &[u8], max_pixels: Option<u64>, min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  let parse = |target_resolution| {
    Image::new(data, &DecodeSettings { target_resolution, ..DecodeSettings::default() }).map_err(ImageError::decode)
  };
  let full = parse(None)?;
  check_pixel_limit(full.width(), full.height(), max_pixels)?;
  let image = match min_side {
    Some(side) => parse(Some((side, side)))?,
    None => full,
  };
  let mut context = DecoderContext::default();
  let decoded = image.decode(&mut context).map_err(ImageError::decode)?;
  let channels = decoded.components().len();
  // Gray becomes RGB, and the channels after the first three, such as alpha, are dropped.
  let pixels: Vec<u8> = decoded
    .data_u8()
    .chunks_exact(channels)
    .flat_map(|pixel| if channels < 3 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] })
    .collect();
  let (width, height) = (image.width(), image.height());
  if pixels.len() != width as usize * height as usize * 3 {
    return Err(ImageError::decode("the decoded JPEG 2000 image does not match its size"));
  }
  Ok(RgbImage { width, height, pixels })
}

#[cfg(test)]
mod tests {
  use super::*;

  const PHOTO: &[u8] = include_bytes!("testdata/photo.jp2");

  #[test]
  fn converts_subsampled_ycbcr_to_rgb() {
    // Pillow 13's pixels for a 6x4 image with 4:2:0 chroma, stored as a JP2 file with the sYCC
    // color space and as a bare codestream, whose color space has to be inferred from the subsampling.
    let pillow = [
      255, 60, 0, 244, 5, 0, 189, 189, 189, 242, 242, 242, 0, 56, 160, 0, 29, 133, 255, 179, 84, 255, 71, 0, 119, 119,
      119, 98, 98, 98, 144, 255, 255, 147, 255, 255, 255, 178, 135, 149, 52, 9, 0, 163, 255, 0, 122, 255, 199, 239, 0,
      7, 47, 0, 104, 7, 0, 153, 56, 13, 0, 66, 237, 0, 199, 255, 15, 55, 0, 137, 177, 0,
    ];
    for data in [include_bytes!("testdata/ycc420.jp2").as_slice(), include_bytes!("testdata/ycc420.j2k")] {
      assert!(is_jp2(data));
      let image = decode(data, None, None).unwrap();
      assert_eq!((image.width, image.height), (6, 4));
      // The rounding of the color conversion differs from Pillow's by at most one level.
      assert!(image.pixels.iter().zip(pillow).all(|(&actual, expected)| actual.abs_diff(expected) <= 1));
    }
  }

  #[test]
  fn skips_the_resolution_levels_the_minimum_side_allows() {
    let size = |min_side| decode(PHOTO, None, min_side).map(|image| (image.width, image.height)).unwrap();
    assert_eq!(size(None), (256, 192));
    assert_eq!(size(Some(192)), (256, 192));
    assert_eq!(size(Some(96)), (128, 96));
    assert_eq!(size(Some(95)), (128, 96));
    assert_eq!(size(Some(48)), (64, 48));
  }

  #[test]
  fn enforces_the_pixel_limit_on_the_full_size() {
    let result = decode(PHOTO, Some(256 * 192 - 1), Some(48));
    assert!(matches!(result, Err(ImageError::TooLarge { pixels: 49152, limit: 49151 })));
    assert!(decode(PHOTO, Some(256 * 192), Some(48)).is_ok());
  }
}
