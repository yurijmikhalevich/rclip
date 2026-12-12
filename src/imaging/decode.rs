use std::io::Cursor;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};

use super::{IMAGE_RAW_EXT, ImageError, RgbImage, check_pixel_limit, heif, jp2, jpeg, jxl, raw};

/// Decodes an encoded image into upright RGB pixels.
///
/// The format is detected from the contents, except that RAW files are selected by `extension`: most RAW formats
/// are TIFF files underneath, so their contents can't tell them apart from TIFFs.
///
/// `max_pixels` of `None` disables the decompression-bomb cap. `min_side` lets the JPEG and JPEG 2000 decoders,
/// and the HEIF decoders on macOS and Windows, downscale while decoding, which skips most of the work for
/// camera-sized photos, as long as the shortest side stays at least that long.
pub fn decode(
  data: &[u8],
  extension: &str,
  max_pixels: Option<u64>,
  min_side: Option<u32>,
) -> Result<RgbImage, ImageError> {
  match format(data, extension)? {
    Format::Raw => raw::decode(data, max_pixels, min_side),
    Format::Heif => heif::decode(data, max_pixels, min_side),
    Format::Jp2 => jp2::decode(data, max_pixels, min_side),
    Format::Jpeg => jpeg::decode(data, max_pixels, min_side).map(|image| image.oriented(super::orientation(data))),
    Format::Jxl => Ok(to_rgb(jxl::decode(data, max_pixels)?)),
    Format::Generic(format) => Ok(to_rgb(decode_generic(data, format, max_pixels)?)),
  }
}

/// Like [`decode`], but flattens transparency onto `background` instead of dropping it.
pub fn decode_flattened(
  data: &[u8],
  extension: &str,
  background: u8,
  min_side: Option<u32>,
) -> Result<RgbImage, ImageError> {
  let image = match format(data, extension)? {
    Format::Generic(format) => decode_generic(data, format, None)?,
    Format::Jxl => jxl::decode(data, None)?,
    _ => return decode(data, extension, None, min_side),
  };
  if image.color().has_alpha() { Ok(flatten(&image.into_rgba8(), background)) } else { Ok(to_rgb(image)) }
}

/// The decoder an image needs.
enum Format {
  Raw,
  Heif,
  Jp2,
  Jpeg,
  Jxl,
  /// Decoded by the `image` crate.
  Generic(ImageFormat),
}

fn format(data: &[u8], extension: &str) -> Result<Format, ImageError> {
  Ok(if IMAGE_RAW_EXT.contains(&extension) {
    Format::Raw
  } else if heif::is_heif(data) {
    Format::Heif
  } else if jp2::is_jp2(data) {
    Format::Jp2
  } else if jxl::is_jxl(data) {
    Format::Jxl
  } else {
    match image::guess_format(data).map_err(|_| ImageError::Unidentified)? {
      ImageFormat::Jpeg => Format::Jpeg,
      format => Format::Generic(format),
    }
  })
}

fn decode_generic(data: &[u8], format: ImageFormat, max_pixels: Option<u64>) -> Result<DynamicImage, ImageError> {
  let reader = || ImageReader::with_format(Cursor::new(data), format);
  let (width, height) = reader().into_dimensions().map_err(|_| ImageError::Unidentified)?;
  check_pixel_limit(width, height, max_pixels)?;
  let mut reader = reader();
  reader.no_limits();
  let mut decoder = reader.into_decoder().map_err(ImageError::decode)?;
  let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
  let mut image = DynamicImage::from_decoder(decoder).map_err(ImageError::decode)?;
  image.apply_orientation(orientation);
  Ok(image)
}

fn flatten(rgba: &image::RgbaImage, background: u8) -> RgbImage {
  let background = u32::from(background);
  let pixels = rgba
    .as_raw()
    .as_chunks::<4>()
    .0
    .iter()
    .flat_map(|pixel| {
      let alpha = u32::from(pixel[3]);
      [0, 1, 2].map(|channel| ((u32::from(pixel[channel]) * alpha + background * (255 - alpha) + 127) / 255) as u8)
    })
    .collect();
  RgbImage { width: rgba.width(), height: rgba.height(), pixels }
}

/// Scales 16-bit samples down and drops any alpha channel.
pub(super) fn to_rgb(image: DynamicImage) -> RgbImage {
  let rgb = image.into_rgb8();
  RgbImage { width: rgb.width(), height: rgb.height(), pixels: rgb.into_raw() }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::imaging::preprocess::{IMAGE_SIZE, preprocess};

  #[test]
  fn turns_tiffs_upright() {
    // 64x32 pixels, red on the left and blue on the right, tagged to be rotated 90° clockwise.
    let image = decode(include_bytes!("testdata/orientation6.tif"), "tif", None, None).unwrap();
    assert_eq!((image.width, image.height), (32, 64));
    let pixel = |x: u32, y: u32| &image.pixels[((y * image.width + x) * 3) as usize..][..3];
    assert_eq!((pixel(16, 8), pixel(16, 56)), ([255, 0, 0].as_slice(), [0, 0, 255].as_slice()));
  }

  #[test]
  fn turns_jpeg_xl_images_upright() {
    // A JPEG XL transcode of a 64x32 JPEG, red on the left and blue on the right, tagged to be rotated 90° clockwise.
    let image = decode(include_bytes!("testdata/orientation6.jxl"), "jxl", None, None).unwrap();
    assert_eq!((image.width, image.height), (32, 64));
    let pixel = |x: u32, y: u32| &image.pixels[((y * image.width + x) * 3) as usize..][..3];
    assert!(pixel(16, 8)[0] > 250 && pixel(16, 56)[2] > 250);
  }

  #[test]
  fn flattens_jpeg_xl_transparency_onto_the_background() {
    // An opaque red pixel and a transparent white one.
    let image = decode_flattened(include_bytes!("testdata/alpha.jxl"), "jxl", 0x12, None).unwrap();
    assert_eq!(image.pixels, [255, 0, 0, 0x12, 0x12, 0x12]);
  }

  #[test]
  fn rejects_jpeg_xl_images_over_the_pixel_limit() {
    let result = decode(include_bytes!("testdata/orientation6.jxl"), "jxl", Some(2047), None);
    assert!(matches!(result, Err(ImageError::TooLarge { pixels: 2048, limit: 2047 })));
  }

  #[test]
  fn flattens_transparency_onto_the_background() {
    let rgba = image::RgbaImage::from_raw(2, 1, vec![255, 0, 0, 255, 255, 255, 255, 0]).unwrap();
    assert_eq!(flatten(&rgba, 0x12).pixels, [255, 0, 0, 0x12, 0x12, 0x12]);
  }

  #[cfg(target_os = "macos")]
  #[test]
  fn detects_heic_images_by_their_contents() {
    let image = decode(include_bytes!("../../tests/e2e/images heic/bee.heic"), "jpg", None, None).unwrap();
    assert_eq!((image.width, image.height), (384, 256));
  }

  #[test]
  fn unknown_data_is_unidentified() {
    assert!(matches!(decode(b"definitely not an image", "jpg", None, None), Err(ImageError::Unidentified)));
  }

  /// A smooth gradient, which JPEG compresses with little loss.
  fn gradient(width: u32, height: u32, color: bool, format: ImageFormat) -> Vec<u8> {
    let image = DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
      let value = ((x * 255 / width + y * 255 / height) / 2) as u8;
      image::Rgb([value, 255 - value, value / 2 + 64])
    }));
    let image = if color { image } else { image.grayscale() };
    let mut data = Vec::new();
    image.write_to(&mut Cursor::new(&mut data), format).unwrap();
    data
  }

  fn decoded_size(data: &[u8], min_side: Option<u32>) -> (u32, u32) {
    let image = decode(data, "", None, min_side).unwrap();
    assert_eq!(image.pixels.len(), (image.width * image.height * 3) as usize);
    (image.width, image.height)
  }

  #[test]
  fn decodes_large_jpegs_at_the_largest_reduction_that_covers_the_minimum_side() {
    let color = gradient(4096, 3072, true, ImageFormat::Jpeg);
    assert_eq!(decoded_size(&color, Some(IMAGE_SIZE)), (512, 384));
    assert_eq!(decoded_size(&color, None), (4096, 3072));
    let gray = gradient(2048, 1536, false, ImageFormat::Jpeg);
    assert_eq!(decoded_size(&gray, Some(IMAGE_SIZE)), (512, 384));
  }

  #[test]
  fn decodes_small_jpegs_and_other_formats_at_full_size() {
    assert_eq!(decoded_size(&gradient(400, 300, true, ImageFormat::Jpeg), Some(IMAGE_SIZE)), (400, 300));
    assert_eq!(decoded_size(&gradient(1024, 768, true, ImageFormat::Png), Some(IMAGE_SIZE)), (1024, 768));
  }

  #[test]
  fn reduced_jpeg_decoding_stays_close_to_the_full_resolution_result() {
    let data = gradient(4096, 3072, true, ImageFormat::Jpeg);
    let reduced = preprocess(&decode(&data, "", None, Some(IMAGE_SIZE)).unwrap());
    let full = preprocess(&decode(&data, "", None, None).unwrap());
    assert!(reduced.iter().zip(&full).all(|(reduced, full)| (reduced - full).abs() <= 0.2));
  }

  #[test]
  fn rejects_images_over_the_pixel_limit() {
    for format in [ImageFormat::Png, ImageFormat::Jpeg] {
      let data = gradient(50, 50, true, format);
      assert!(matches!(decode(&data, "", Some(100), None), Err(ImageError::TooLarge { pixels: 2500, limit: 100 })));
      assert!(decode(&data, "", Some(2500), None).is_ok());
      assert!(decode(&data, "", None, None).is_ok());
    }
  }
}
