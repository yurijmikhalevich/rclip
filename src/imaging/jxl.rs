use std::io::Cursor;

use image::{DynamicImage, ImageDecoder};
use jxl_image_rs_integration::JxlDecoder;

use super::{ImageError, check_pixel_limit};

const CODESTREAM_SIGNATURE: &[u8] = b"\xff\x0a";
const CONTAINER_SIGNATURE: &[u8] = b"\x00\x00\x00\x0cJXL \r\n\x87\n";

pub fn is_jxl(data: &[u8]) -> bool {
  data.starts_with(CODESTREAM_SIGNATURE) || data.starts_with(CONTAINER_SIGNATURE)
}

/// The pixels come out upright: the decoder applies the orientation stored in the image.
pub fn decode(data: &[u8], max_pixels: Option<u64>) -> Result<DynamicImage, ImageError> {
  let decoder = JxlDecoder::new(Cursor::new(data)).map_err(ImageError::decode)?;
  let (width, height) = decoder.dimensions();
  check_pixel_limit(width, height, max_pixels)?;
  DynamicImage::from_decoder(decoder).map_err(ImageError::decode)
}
