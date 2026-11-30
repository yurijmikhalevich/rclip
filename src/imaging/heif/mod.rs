//! Only the operating system's codecs are used, so that rclip never ships a patent-encumbered HEVC decoder;
//! where the system has none, HEIF images are unsupported.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "macos")]
pub use macos::decode;
#[cfg(windows)]
pub use windows::decode;

/// An ISO media file whose `ftyp` box lists a HEIF brand.
pub fn is_heif(data: &[u8]) -> bool {
  let Some(size) = data.first_chunk::<4>().map(|size| u32::from_be_bytes(*size)) else { return false };
  // The box holds the major brand, a minor version (a number, which never matches a brand), and then the
  // compatible brands.
  let fields = data.get(8..usize::try_from(size).unwrap_or(usize::MAX).min(data.len())).unwrap_or_default();
  data.get(4..8) == Some(b"ftyp".as_slice())
    && fields.as_chunks::<4>().0.iter().any(|brand| matches!(brand, b"mif1" | b"msf1" | b"heic" | b"heix"))
}

#[cfg(not(any(target_os = "macos", windows)))]
pub fn decode(
  _data: &[u8],
  _max_pixels: Option<u64>,
  _min_side: Option<u32>,
) -> Result<super::RgbImage, super::ImageError> {
  Err(super::ImageError::decode("native HEIF decoding is available only on macOS and Windows"))
}
