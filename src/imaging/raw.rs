use std::ffi::{CStr, c_char, c_int, c_uint, c_ushort, c_void};

use image::metadata::Orientation;

use super::preprocess::IMAGE_SIZE;
use super::{ImageError, RgbImage, check_pixel_limit};

// LibRaw decodes deflate-compressed DNGs with zlib; referencing the crate makes sure it is linked.
use libz_sys as _;

/// Only the embedded preview needs turning upright; LibRaw's processing outputs upright pixels.
pub fn decode(data: &[u8], max_pixels: Option<u64>, min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  let raw = LibRaw::open(data)?;
  // The embedded JPEG preview is usually large enough for the model input and far cheaper to decode than
  // demosaicing the sensor, so prefer it and process the sensor only when the preview is too small or broken.
  if let Some(jpeg) = raw.jpeg_thumbnail()
    // A reduction must not take the preview below the size that makes it usable.
    && let Ok(preview) = super::jpeg::decode(&jpeg, max_pixels, min_side.map(|side| side.max(IMAGE_SIZE)))
    && preview.width.min(preview.height) >= IMAGE_SIZE
  {
    // The orientation tag of the TIFF image holding the preview overrides the preview's own EXIF: iPhone ProRAW stores
    // its preview sideways, turned by that tag, with EXIF saying it is upright.
    let orientation = raw.preview_orientation().unwrap_or_else(|| super::orientation(&jpeg));
    return Ok(preview.oriented(orientation));
  }
  // Processing unpacks the whole sensor, so the pixel limit applies to the sensor size.
  let (width, height) = raw.raw_size();
  check_pixel_limit(width, height, max_pixels)?;
  raw.process_half_size()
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
  fn rclip_libraw_preview_exif_orientation(data: *const LibRawData) -> c_int;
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
    // SAFETY: LibRaw reads from `data` only while the handle is used, which `decode` keeps within
    // the lifetime of `data`.
    if unsafe { libraw_open_buffer(raw.0, data.as_ptr().cast(), data.len()) } != 0 {
      return Err(ImageError::Unidentified);
    }
    Ok(raw)
  }

  fn jpeg_thumbnail(&self) -> Option<Vec<u8>> {
    // SAFETY: the handle is valid and opened.
    if unsafe { libraw_unpack_thumb(self.0) } != 0 {
      return None;
    }
    let (kind, image) = self.take_image(libraw_dcraw_make_mem_thumb).ok()?;
    (kind == LIBRAW_IMAGE_JPEG).then_some(image.pixels)
  }

  /// The turn recorded for the preview by the TIFF image holding it, if any.
  fn preview_orientation(&self) -> Option<Orientation> {
    // SAFETY: the handle is valid and opened.
    let exif = unsafe { rclip_libraw_preview_exif_orientation(self.0) };
    u8::try_from(exif)
      .ok()
      .and_then(Orientation::from_exif)
      .filter(|orientation| *orientation != Orientation::NoTransforms)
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

  /// Copies out and frees an image LibRaw made. A JPEG thumbnail's encoded bytes are returned in `pixels`.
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
      let result = if (*image).kind != LIBRAW_IMAGE_JPEG && ((*image).colors != 3 || (*image).bits != 8) {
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
  fn turns_the_preview_by_the_orientation_of_the_tiff_image_holding_it() {
    // A 448x256 JPEG preview, red on the left and blue on the right, which the DNG's Orientation tag turns 90° clockwise
    // while the preview's own EXIF says it is upright.
    assert_turned_upright(concat!(env!("CARGO_MANIFEST_DIR"), "/src/imaging/testdata/rotated_preview.dng"));
  }

  #[test]
  fn turns_the_preview_by_its_own_exif_when_the_tiff_image_holding_it_is_upright() {
    // The same preview, with the turn in its own EXIF and the DNG's Orientation tag saying it is upright.
    assert_turned_upright(concat!(env!("CARGO_MANIFEST_DIR"), "/src/imaging/testdata/rotated_preview_exif.dng"));
  }

  fn assert_turned_upright(path: &str) {
    let image = decode(&std::fs::read(path).unwrap(), None, None).unwrap();
    assert_eq!((image.width, image.height), (256, 448));
    let pixel = |y: u32| &image.pixels[(y * image.width * 3) as usize..][..3];
    assert!(pixel(0)[0] > 250 && pixel(0)[2] < 5, "red is at the top");
    assert!(pixel(image.height - 1)[2] > 250 && pixel(image.height - 1)[0] < 5, "blue is at the bottom");
  }

  #[test]
  fn applies_the_pixel_limit_to_the_sensor_before_processing() {
    // This DNG has no JPEG preview, so decoding it means processing its 3920x2638 sensor data.
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/e2e/images raw/RAW_LEICA_M8.DNG")).unwrap();
    let result = decode(&data, Some(10_000_000), None);
    assert!(matches!(result, Err(ImageError::TooLarge { pixels: 10_340_960, limit: 10_000_000 })));
  }
}
