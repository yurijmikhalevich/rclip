use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

use crate::imaging::{ImageError, RgbImage, check_pixel_limit};

const COLORSPACE_RGB: c_int = 1;
const CHROMA_INTERLEAVED_RGB: c_int = 10;
const CHANNEL_INTERLEAVED: c_int = 10;
/// The (code, subcode) pairs that older and newer libheif versions report a missing decoder with.
const NO_DECODER: [(c_int, c_int); 2] = [(4, 3000), (11, 6003)];

#[repr(C)]
struct HeifError {
  code: c_int,
  subcode: c_int,
  message: *const c_char,
}

/// The start of libheif's `heif_decoding_options`, up to `strict_decoding`, which its version 3 added.
#[repr(C)]
struct DecodingOptions {
  version: u8,
  ignore_transformations: u8,
  progress: [*mut c_void; 4],
  convert_hdr_to_8bit: u8,
  strict_decoding: u8,
}

type Free = unsafe extern "C" fn(*mut c_void);

struct Libheif {
  version: String,
  context_alloc: unsafe extern "C" fn() -> *mut c_void,
  context_free: Free,
  read_from_memory_without_copy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, *const c_void) -> HeifError,
  get_primary_image_handle: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> HeifError,
  handle_get_ispe_width: unsafe extern "C" fn(*mut c_void) -> c_int,
  handle_get_ispe_height: unsafe extern "C" fn(*mut c_void) -> c_int,
  handle_release: Free,
  decoding_options_alloc: unsafe extern "C" fn() -> *mut c_void,
  decoding_options_free: Free,
  decode_image: unsafe extern "C" fn(*mut c_void, *mut *mut c_void, c_int, c_int, *const c_void) -> HeifError,
  image_get_width: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
  image_get_height: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
  image_get_plane_readonly: unsafe extern "C" fn(*mut c_void, c_int, *mut c_int) -> *const u8,
  image_release: Free,
}

struct Owned(*mut c_void, Free);

impl Drop for Owned {
  fn drop(&mut self) {
    if !self.0.is_null() {
      // SAFETY: the pointer came from libheif, which frees it with this function.
      unsafe { (self.1)(self.0) }
    }
  }
}

pub fn decode(data: &[u8], max_pixels: Option<u64>, _min_side: Option<u32>) -> Result<RgbImage, ImageError> {
  static LIBHEIF: OnceLock<Result<Libheif, String>> = OnceLock::new();
  let heif = LIBHEIF.get_or_init(load).as_ref().map_err(|reason| ImageError::NoHeifCodec(reason.clone()))?;
  // SAFETY: each call follows libheif's C API, and every object is freed by its guard after its last use.
  unsafe {
    let context = Owned((heif.context_alloc)(), heif.context_free);
    if context.0.is_null() {
      return Err(ImageError::decode("libheif could not allocate a context"));
    }
    // `data` outlives the context, as reading without a copy requires.
    heif.check((heif.read_from_memory_without_copy)(context.0, data.as_ptr().cast(), data.len(), std::ptr::null()))?;
    let mut handle = Owned(std::ptr::null_mut(), heif.handle_release);
    heif.check((heif.get_primary_image_handle)(context.0, &mut handle.0))?;
    // The pixel limit applies to the coded image, which libheif decodes in full before cropping it.
    let (width, height) = ((heif.handle_get_ispe_width)(handle.0), (heif.handle_get_ispe_height)(handle.0));
    let (Ok(width @ 1..), Ok(height @ 1..)) = (u32::try_from(width), u32::try_from(height)) else {
      return Err(ImageError::decode("libheif returned invalid image dimensions"));
    };
    check_pixel_limit(width, height, max_pixels)?;
    let options = Owned((heif.decoding_options_alloc)(), heif.decoding_options_free);
    let settings = options.0.cast::<DecodingOptions>();
    // Strict decoding fails on grid tiles that libheif can't decode, which it otherwise leaves blank, and makes
    // versions 1.21.0 to 1.23.2 report a missing tile decoder as such rather than as a generic error.
    if !settings.is_null() && (*settings).version >= 3 {
      (*settings).strict_decoding = 1;
    }
    // libheif applies the image's rotation and mirroring itself.
    let mut image = Owned(std::ptr::null_mut(), heif.image_release);
    heif.check((heif.decode_image)(handle.0, &mut image.0, COLORSPACE_RGB, CHROMA_INTERLEAVED_RGB, options.0))?;
    let width = (heif.image_get_width)(image.0, CHANNEL_INTERLEAVED);
    let height = (heif.image_get_height)(image.0, CHANNEL_INTERLEAVED);
    let mut stride: c_int = 0;
    let plane = (heif.image_get_plane_readonly)(image.0, CHANNEL_INTERLEAVED, &mut stride);
    let (Ok(width @ 1..), Ok(height @ 1..), Ok(stride)) =
      (u32::try_from(width), u32::try_from(height), usize::try_from(stride))
    else {
      return Err(ImageError::decode("libheif returned an invalid image"));
    };
    let row = width as usize * 3;
    if plane.is_null() || stride < row {
      return Err(ImageError::decode("libheif returned an invalid image"));
    }
    // Each slice stops at the row's last pixel, because libheif leaves the padding after it uninitialized.
    let rows = (0..height as usize).map(|y| std::slice::from_raw_parts(plane.add(y * stride), row));
    let pixels = rows.collect::<Vec<_>>().concat();
    Ok(RgbImage { width, height, pixels })
  }
}

impl Libheif {
  fn check(&self, error: HeifError) -> Result<(), ImageError> {
    if error.code == 0 {
      return Ok(());
    }
    if NO_DECODER.contains(&(error.code, error.subcode)) {
      return Err(ImageError::NoHeifCodec("the system's libheif has no decoder for the image's codec".into()));
    }
    // SAFETY: the message lives as long as the context, which is still alive.
    let message = unsafe { CStr::from_ptr(error.message) }.to_string_lossy();
    Err(ImageError::decode(format!("libheif {}: {}", self.version, message.trim_end())))
  }
}

fn load() -> Result<Libheif, String> {
  if crate::snap::is_snap() {
    return Err("the snap can't decode HEIF images".into());
  }
  // SAFETY: loading libheif runs only its initializers.
  let library = unsafe { libc::dlopen(c"libheif.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
  if library.is_null() {
    return Err("the system has no libheif to decode HEIF images".into());
  }
  // SAFETY: each name is a libheif function with the signature its type declares.
  unsafe {
    // heif_init, added in libheif 1.13, loads the decoder plugins. rclip never calls heif_deinit, because libheif
    // stays loaded until the process exits.
    if let Ok(init) = function::<unsafe extern "C" fn(*const c_void) -> HeifError>(library, c"heif_init") {
      init(std::ptr::null());
    }
    let get_version = function::<unsafe extern "C" fn() -> *const c_char>(library, c"heif_get_version")?;
    Ok(Libheif {
      version: CStr::from_ptr(get_version()).to_string_lossy().into_owned(),
      context_alloc: function(library, c"heif_context_alloc")?,
      context_free: function(library, c"heif_context_free")?,
      read_from_memory_without_copy: function(library, c"heif_context_read_from_memory_without_copy")?,
      get_primary_image_handle: function(library, c"heif_context_get_primary_image_handle")?,
      handle_get_ispe_width: function(library, c"heif_image_handle_get_ispe_width")?,
      handle_get_ispe_height: function(library, c"heif_image_handle_get_ispe_height")?,
      handle_release: function(library, c"heif_image_handle_release")?,
      decoding_options_alloc: function(library, c"heif_decoding_options_alloc")?,
      decoding_options_free: function(library, c"heif_decoding_options_free")?,
      decode_image: function(library, c"heif_decode_image")?,
      image_get_width: function(library, c"heif_image_get_width")?,
      image_get_height: function(library, c"heif_image_get_height")?,
      image_get_plane_readonly: function(library, c"heif_image_get_plane_readonly")?,
      image_release: function(library, c"heif_image_release")?,
    })
  }
}

/// # Safety
///
/// `F` must be a function pointer type matching the C signature of the function `name`.
unsafe fn function<F>(library: *mut c_void, name: &CStr) -> Result<F, String> {
  // SAFETY: the library stays loaded for the life of the process.
  let address = unsafe { libc::dlsym(library, name.as_ptr()) };
  if address.is_null() {
    return Err(format!("the system's libheif has no {}", name.to_string_lossy()));
  }
  // SAFETY: the caller guarantees that `F` is a function pointer type, which has the size of a pointer.
  Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&address) })
}

#[cfg(test)]
mod tests {
  use crate::imaging::decode;

  /// libheif's default AV1 decoders cover this image, so CI runs this with the system's libheif and no HEVC decoder.
  #[test]
  #[ignore = "needs the system's libheif"]
  fn decodes_an_av1_coded_heif_image() {
    let image = decode(include_bytes!("../../../tests/fixtures/av1.heif"), "heic", None, None).unwrap();
    let expected = decode(include_bytes!("../../../tests/e2e/images heic/bee.jpg"), "jpg", None, None).unwrap();
    assert_eq!((image.width, image.height), (expected.width, expected.height));
    let difference: usize = image
      .pixels
      .iter()
      .zip(&expected.pixels)
      .map(|(&actual, &expected)| usize::from(actual.abs_diff(expected)))
      .sum();
    assert!(difference < 10 * expected.pixels.len(), "the mean difference is {}", difference / expected.pixels.len());
  }
}
