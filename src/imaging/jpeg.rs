//! JPEG decoding with libjpeg-turbo, the decoder Pillow uses, so pixels match the Python version.

use std::ffi::CStr;

use turbojpeg_sys as tj;

use super::{ImageError, RgbImage, check_pixel_limit};

struct Decompressor(tj::tjhandle);

impl Drop for Decompressor {
  fn drop(&mut self) {
    // SAFETY: the handle came from tj3Init and is destroyed exactly once.
    unsafe { tj::tj3Destroy(self.0) }
  }
}

impl Decompressor {
  fn new() -> Result<Self, ImageError> {
    // SAFETY: tj3Init has no preconditions; a null handle is reported as an error.
    let handle = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_DECOMPRESS as libc::c_int) };
    if handle.is_null() {
      return Err(ImageError::decode("cannot initialize libjpeg-turbo"));
    }
    Ok(Decompressor(handle))
  }

  fn error(&self) -> String {
    // SAFETY: the handle is valid and tj3GetErrorStr returns a NUL-terminated string.
    unsafe { CStr::from_ptr(tj::tj3GetErrorStr(self.0)) }.to_string_lossy().into_owned()
  }

  fn get(&self, parameter: tj::TJPARAM) -> i32 {
    // SAFETY: the handle is valid.
    unsafe { tj::tj3Get(self.0, parameter as libc::c_int) }
  }

  /// Whether a TurboJPEG call failed. Like Pillow, recoverable problems (libjpeg warnings such as extraneous
  /// bytes or a truncated file) still produce an image; only fatal errors fail.
  fn failed(&self, result: libc::c_int) -> bool {
    // SAFETY: the handle is valid.
    result != 0 && unsafe { tj::tj3GetErrorCode(self.0) } != tj::TJERR_TJERR_WARNING as libc::c_int
  }

  /// Decompresses into `pixels`.
  fn decompress(&self, data: &[u8], pixels: &mut [u8], format: tj::TJPF) -> Result<(), ImageError> {
    // SAFETY: the caller sizes `pixels` for the whole image in `format`; a pitch of 0 means
    // tightly packed rows.
    let result =
      unsafe { tj::tj3Decompress8(self.0, data.as_ptr(), data.len() as tj::size_t, pixels.as_mut_ptr(), 0, format) };
    if self.failed(result) {
      return Err(ImageError::decode(self.error()));
    }
    Ok(())
  }
}

/// Decodes a JPEG. Like Pillow's `draft`, `min_side` picks the largest DCT reduction (down to 1/8) that keeps
/// the shortest side at least that long, which skips most of the decoding work.
pub fn decode(data: &[u8], max_pixels: Option<u64>, min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  let decompressor = Decompressor::new()?;
  // SAFETY: the handle is valid and `data` is a readable buffer of the given length.
  if decompressor.failed(unsafe { tj::tj3DecompressHeader(decompressor.0, data.as_ptr(), data.len() as tj::size_t) }) {
    return Err(ImageError::Unidentified);
  }
  let width = decompressor.get(tj::TJPARAM_TJPARAM_JPEGWIDTH) as u32;
  let height = decompressor.get(tj::TJPARAM_TJPARAM_JPEGHEIGHT) as u32;
  if width == 0 || height == 0 {
    return Err(ImageError::Unidentified);
  }
  check_pixel_limit(width, height, max_pixels)?;
  // Lossless JPEGs have no DCT to reduce.
  let reduction = match min_side {
    Some(min_side) if decompressor.get(tj::TJPARAM_TJPARAM_LOSSLESS) != 1 => {
      let scale = width.min(height) / min_side.max(1);
      [8, 4, 2].into_iter().find(|&reduction| scale >= reduction).unwrap_or(1)
    }
    _ => 1,
  };
  let factor = tj::tjscalingfactor { num: 1, denom: reduction as libc::c_int };
  // SAFETY: the handle is valid.
  if unsafe { tj::tj3SetScalingFactor(decompressor.0, factor) } != 0 {
    return Err(ImageError::decode(decompressor.error()));
  }
  let (width, height) = (width.div_ceil(reduction), height.div_ceil(reduction));
  let pixel_count = width as usize * height as usize;
  match decompressor.get(tj::TJPARAM_TJPARAM_COLORSPACE) as tj::TJCS {
    tj::TJCS_TJCS_CMYK | tj::TJCS_TJCS_YCCK => {
      let mut cmyk = vec![0u8; pixel_count * 4];
      decompressor.decompress(data, &mut cmyk, tj::TJPF_TJPF_CMYK)?;
      Ok(RgbImage { width, height, pixels: cmyk_to_rgb(&cmyk) })
    }
    tj::TJCS_TJCS_GRAY => {
      let mut luma = vec![0u8; pixel_count];
      decompressor.decompress(data, &mut luma, tj::TJPF_TJPF_GRAY)?;
      Ok(RgbImage::from_luma(width, height, &luma))
    }
    _ => {
      let mut pixels = vec![0u8; pixel_count * 3];
      decompressor.decompress(data, &mut pixels, tj::TJPF_TJPF_RGB)?;
      Ok(RgbImage { width, height, pixels })
    }
  }
}

/// Pillow's `cmyk2rgb` on inverted CMYK. Photoshop writes CMYK inverted and libjpeg passes it through
/// as-is; Pillow assumes that convention for every CMYK JPEG, Adobe marker or not.
fn cmyk_to_rgb(cmyk: &[u8]) -> Vec<u8> {
  let muldiv255 = |a: i32, b: i32| {
    let tmp = a * b + 128;
    ((tmp >> 8) + tmp) >> 8
  };
  cmyk
    .as_chunks::<4>()
    .0
    .iter()
    .flat_map(|pixel| {
      let pixel = [pixel[0], pixel[1], pixel[2], pixel[3]].map(|value| 255 - i32::from(value));
      let nk = 255 - pixel[3];
      [pixel[0], pixel[1], pixel[2]].map(|value| (nk - muldiv255(value, nk)).clamp(0, 255) as u8)
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn cmyk_conversion_matches_pillow() {
    assert_eq!(cmyk_to_rgb(&[255, 255, 255, 255]), [255, 255, 255]);
    assert_eq!(cmyk_to_rgb(&[255, 255, 255, 0]), [0, 0, 0]);
    assert_eq!(cmyk_to_rgb(&[0, 255, 127, 255]), [0, 255, 127]);
  }

  #[test]
  fn inverts_cmyk_without_an_adobe_marker_like_pillow() {
    // Cyan on the left and white on the right, as Pillow decodes it.
    let image = decode(include_bytes!("testdata/cmyk_no_adobe.jpg"), None, None).unwrap();
    let pixel = |x: usize, y: usize| &image.pixels[(y * image.width as usize + x) * 3..][..3];
    assert_eq!((pixel(2, 4), pixel(13, 4)), ([0, 255, 255].as_slice(), [255, 255, 255].as_slice()));
  }

  #[test]
  fn rejects_non_jpeg_data() {
    assert!(matches!(decode(b"not a jpeg", None, None), Err(ImageError::Unidentified)));
  }

  #[test]
  fn decodes_truncated_files_like_pillow() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/e2e/images/cat.jpg");
    let data = std::fs::read(path).unwrap();
    let image = decode(&data[..data.len() / 2], None, None).unwrap();
    assert_eq!((image.width, image.height), (384, 256));
  }

  #[test]
  fn decodes_files_with_extraneous_bytes_in_their_header() {
    let mut data = Vec::new();
    let image = image::RgbImage::from_pixel(16, 16, image::Rgb([10, 200, 30]));
    image.write_to(&mut std::io::Cursor::new(&mut data), image::ImageFormat::Jpeg).unwrap();
    // libjpeg warns about bytes between segments and skips them; these go right after the APP0 segment.
    let after_app0 = 4 + usize::from(u16::from_be_bytes([data[4], data[5]]));
    data.splice(after_app0..after_app0, [0x12, 0x34, 0x56]);
    let image = decode(&data, None, None).unwrap();
    assert_eq!((image.width, image.height, &image.pixels[..3]), (16, 16, [10, 200, 30].as_slice()));
  }

  #[test]
  fn drafts_the_largest_reduction_that_keeps_the_minimum_side() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/e2e/images/cat.jpg");
    let data = std::fs::read(path).unwrap();
    let size = |min_side| {
      let image = decode(&data, None, Some(min_side)).unwrap();
      assert_eq!(image.pixels.len(), (image.width * image.height * 3) as usize);
      (image.width, image.height)
    };
    assert_eq!(size(256), (384, 256));
    assert_eq!(size(128), (192, 128));
    assert_eq!(size(60), (96, 64));
    assert_eq!(size(1), (48, 32));
  }
}
