use std::ffi::{CStr, c_char, c_int, c_uint, c_ushort, c_void};

use super::decode::to_rgb;
use super::preprocess::IMAGE_SIZE;
use super::{ImageError, RgbImage, check_pixel_limit, jpeg, jxl};

// LibRaw decodes deflate-compressed DNGs with zlib; referencing the crate makes sure it is linked.
use libz_sys as _;

/// Only a JPEG preview needs turning upright by its EXIF orientation; the JPEG XL decoder and LibRaw's processing
/// output upright pixels.
pub fn decode(data: &[u8], max_pixels: Option<u64>, min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  let raw = LibRaw::open(data)?;
  // The embedded preview is usually large enough for the model input and far cheaper to decode than
  // demosaicing the sensor, so prefer it and process the sensor only when the preview is too small or broken.
  if let Some(preview) = raw.preview()
    && let Ok(preview) = decode_preview(preview, max_pixels, min_side)
    && preview.width.min(preview.height) >= IMAGE_SIZE
  {
    return Ok(preview);
  }
  // Processing unpacks the whole sensor, so the pixel limit applies to the sensor size.
  let (width, height) = raw.raw_size();
  check_pixel_limit(width, height, max_pixels)?;
  raw.process_half_size()
}

fn decode_preview(preview: Preview, max_pixels: Option<u64>, min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  match preview {
    Preview::Jpeg(data) => {
      // A reduction must not take the preview below the size that makes it usable.
      let image = jpeg::decode(&data, max_pixels, min_side.map(|side| side.max(IMAGE_SIZE)))?;
      Ok(image.oriented(super::orientation(&data)))
    }
    Preview::Jxl(data) => Ok(to_rgb(jxl::decode(&data, max_pixels)?)),
  }
}

/// An embedded preview's encoded bytes.
enum Preview {
  Jpeg(Vec<u8>),
  Jxl(Vec<u8>),
}

/// LibRaw's `libraw_data_t`, used only through pointers.
#[repr(C)]
struct LibRawData {
  _private: [u8; 0],
}

/// LibRaw's `libraw_processed_image_t`.
#[repr(C)]
struct ProcessedImage {
  kind: c_int,
  height: c_ushort,
  width: c_ushort,
  colors: c_ushort,
  bits: c_ushort,
  data_size: c_uint,
  data: [u8; 1],
}

const LIBRAW_IMAGE_JPEG: c_int = 1;
const LIBRAW_IMAGE_BITMAP: c_int = 2;
const LIBRAW_IMAGE_JPEGXL: c_int = 3;

unsafe extern "C" {
  fn libraw_init(flags: c_uint) -> *mut LibRawData;
  fn libraw_open_buffer(data: *mut LibRawData, buffer: *const c_void, size: usize) -> c_int;
  fn libraw_get_raw_width(data: *mut LibRawData) -> c_int;
  fn libraw_get_raw_height(data: *mut LibRawData) -> c_int;
  fn libraw_unpack_thumb(data: *mut LibRawData) -> c_int;
  fn libraw_unpack(data: *mut LibRawData) -> c_int;
  fn libraw_dcraw_process(data: *mut LibRawData) -> c_int;
  fn libraw_dcraw_make_mem_thumb(data: *mut LibRawData, error: *mut c_int) -> *mut ProcessedImage;
  fn libraw_dcraw_make_mem_image(data: *mut LibRawData, error: *mut c_int) -> *mut ProcessedImage;
  fn libraw_dcraw_clear_mem(image: *mut ProcessedImage);
  fn libraw_close(data: *mut LibRawData);
  fn libraw_strerror(error: c_int) -> *const c_char;
  /// Defined in `raw_params.cpp`.
  fn rclip_libraw_use_half_size(data: *mut LibRawData);
  /// Defined in `raw_params.cpp`.
  fn rclip_libraw_allow_jpegxl_previews(data: *mut LibRawData);
}

struct LibRaw(*mut LibRawData);

impl LibRaw {
  fn open(data: &[u8]) -> Result<Self, ImageError> {
    // SAFETY: libraw_init allocates a fresh handle; it is freed in Drop.
    let handle = unsafe { libraw_init(0) };
    if handle.is_null() {
      return Err(ImageError::decode("LibRaw could not be initialized"));
    }
    let raw = LibRaw(handle);
    // SAFETY: the handle is valid; the option has to be set before opening, which is when LibRaw picks the preview.
    unsafe { rclip_libraw_allow_jpegxl_previews(raw.0) };
    // SAFETY: LibRaw reads from `data` only while the handle is used, which `decode` keeps within
    // the lifetime of `data`.
    if unsafe { libraw_open_buffer(raw.0, data.as_ptr().cast(), data.len()) } != 0 {
      return Err(ImageError::Unidentified);
    }
    Ok(raw)
  }

  fn preview(&self) -> Option<Preview> {
    // SAFETY: the handle is valid and opened.
    if unsafe { libraw_unpack_thumb(self.0) } != 0 {
      return None;
    }
    match self.take_image(libraw_dcraw_make_mem_thumb).ok()? {
      (LIBRAW_IMAGE_JPEG, image) => Some(Preview::Jpeg(image.pixels)),
      (LIBRAW_IMAGE_JPEGXL, image) => Some(Preview::Jxl(image.pixels)),
      _ => None,
    }
  }

  fn raw_size(&self) -> (u32, u32) {
    // SAFETY: the handle is valid and opened.
    unsafe { (libraw_get_raw_width(self.0).unsigned_abs(), libraw_get_raw_height(self.0).unsigned_abs()) }
  }

  fn process_half_size(&self) -> Result<RgbImage, ImageError> {
    // SAFETY: the handle is valid and opened.
    unsafe {
      rclip_libraw_use_half_size(self.0);
      check(libraw_unpack(self.0))?;
      check(libraw_dcraw_process(self.0))?;
    }
    let (_, image) = self.take_image(libraw_dcraw_make_mem_image)?;
    if image.pixels.len() != image.width as usize * image.height as usize * 3 {
      return Err(ImageError::decode("LibRaw produced an unexpected pixel format"));
    }
    Ok(image)
  }

  /// Copies out and frees an image LibRaw made. An encoded thumbnail's bytes are returned in `pixels`.
  fn take_image(
    &self,
    make: unsafe extern "C" fn(*mut LibRawData, *mut c_int) -> *mut ProcessedImage,
  ) -> Result<(c_int, RgbImage), ImageError> {
    let mut error = 0;
    // SAFETY: the handle is valid; the returned image is copied before being released.
    unsafe {
      let image = make(self.0, &mut error);
      if image.is_null() {
        check(error)?;
        return Err(ImageError::decode("LibRaw could not produce an image"));
      }
      // The payload runs past the one-byte `data` field, so the pointer comes from the field's raw address rather
      // than a reference to it, which would only cover that byte.
      let data = (&raw const (*image).data).cast::<u8>();
      let bytes = std::slice::from_raw_parts(data, (*image).data_size as usize).to_vec();
      let result = if (*image).kind == LIBRAW_IMAGE_BITMAP && ((*image).colors != 3 || (*image).bits != 8) {
        Err(ImageError::decode("LibRaw produced an unexpected pixel format"))
      } else {
        let (width, height) = (u32::from((*image).width), u32::from((*image).height));
        Ok(((*image).kind, RgbImage { width, height, pixels: bytes }))
      };
      libraw_dcraw_clear_mem(image);
      result
    }
  }
}

impl Drop for LibRaw {
  fn drop(&mut self) {
    // SAFETY: the handle was created by libraw_init and is closed exactly once.
    unsafe { libraw_close(self.0) }
  }
}

fn check(code: c_int) -> Result<(), ImageError> {
  if code == 0 {
    return Ok(());
  }
  // SAFETY: libraw_strerror returns a pointer to a static string.
  let message = unsafe { CStr::from_ptr(libraw_strerror(code)) };
  Err(ImageError::decode(message.to_string_lossy()))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn uses_the_preview_for_thumbnails_smaller_than_the_model_input() {
    // The embedded preview is 1616x1080, so a 1/4 reduction keeps it at least IMAGE_SIZE tall.
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/e2e/images raw/boats on a lake.ARW")).unwrap();
    let image = decode(&data, None, Some(64)).unwrap();
    assert_eq!((image.width, image.height), (404, 270));
  }

  #[test]
  fn uses_jpeg_xl_previews() {
    // A 384x256 JPEG XL preview of a photo, next to a 32x32 sensor image.
    let image = decode(include_bytes!("testdata/jxl_preview.dng"), None, None).unwrap();
    assert_eq!((image.width, image.height), (384, 256));
  }

  #[test]
  fn applies_the_pixel_limit_to_the_sensor_before_processing() {
    // This DNG has no JPEG preview, so decoding it means processing its 3920x2638 sensor data.
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/e2e/images raw/RAW_LEICA_M8.DNG")).unwrap();
    let result = decode(&data, Some(10_000_000), None);
    assert!(matches!(result, Err(ImageError::TooLarge { pixels: 10_340_960, limit: 10_000_000 })));
  }
}
