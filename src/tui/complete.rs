//! Completes the path at the end of a search term from the files on disk.

/// The characters that separate folders in a path.
pub const SEPARATORS: &[char] = if cfg!(windows) { &['/', '\\'] } else { &['/'] };

/// Splits `path` into its folder, which ends with a separator, and the start of the name in it.
pub fn split(path: &str) -> Option<(&str, &str)> {
  Some(path.split_at(path.rfind(SEPARATORS)? + 1))
}

/// The folders and the image files rclip indexes in `folder`, which [`split`] gives, sorted by name ignoring case.
/// A folder's name ends with the separator that `folder` ends with.
pub fn list(folder: &str) -> Vec<String> {
  let separator = &folder[folder.len() - 1..];
  let Ok(entries) = std::fs::read_dir(folder) else { return Vec::new() };
  let mut names: Vec<String> = entries
    .flatten()
    .filter_map(|entry| {
      let name = entry.file_name().into_string().ok()?;
      // A link is listed as what it links to. Only files are images: reading a named pipe could wait forever.
      let mut file_type = entry.file_type().ok()?;
      if file_type.is_symlink() {
        file_type = std::fs::metadata(entry.path()).ok()?.file_type();
      }
      if file_type.is_dir() {
        Some(format!("{name}{separator}"))
      } else {
        (file_type.is_file() && crate::walk::is_image(&name)).then_some(name)
      }
    })
    .collect();
  names.sort_by_key(|name| name.to_lowercase());
  names
}

/// The `names` that start with `start`, ignoring case. Hidden ones match only a `start` that starts with a dot.
pub fn matching<'a>(names: &'a [String], start: &str) -> impl Iterator<Item = &'a String> {
  let start = start.to_lowercase();
  names
    .iter()
    .filter(move |name| name.to_lowercase().starts_with(&start) && (!name.starts_with('.') || start.starts_with('.')))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn lists_folders_and_images_and_matches_them_ignoring_case() {
    let directory = tempfile::tempdir().unwrap();
    for folder in ["Cats", "cars", ".hidden", "dogs"] {
      std::fs::create_dir(directory.path().join(folder)).unwrap();
    }
    for file in ["cat.JPG", "cat.txt", "Car.heic", ".cat.jpg", "dog.png"] {
      std::fs::write(directory.path().join(file), "").unwrap();
    }
    #[cfg(unix)]
    {
      std::os::unix::fs::symlink(directory.path().join("Cats"), directory.path().join("cat-link")).unwrap();
      std::os::unix::fs::symlink(directory.path().join("cat.JPG"), directory.path().join("cat-link.jpg")).unwrap();
      std::os::unix::fs::symlink(directory.path().join("missing"), directory.path().join("cat-broken.jpg")).unwrap();
      let pipe = std::ffi::CString::new(directory.path().join("cat-pipe.jpg").to_str().unwrap()).unwrap();
      // SAFETY: the path is a valid C string.
      assert_eq!(unsafe { libc::mkfifo(pipe.as_ptr(), 0o644) }, 0);
    }
    let folder = format!("{}/", directory.path().to_str().unwrap());
    let names = list(&folder);
    let completed = |start: &str| -> Vec<&str> { matching(&names, start).map(String::as_str).collect() };
    // The links are to a folder and an image, while the pipe and the broken link are left out.
    let links: &[&str] = if cfg!(unix) { &["cat-link.jpg", "cat-link/"] } else { &[] };
    assert_eq!(completed("ca"), [&["Car.heic", "cars/"][..], links, &["cat.JPG", "Cats/"]].concat());
    assert_eq!(completed("CAT"), [links, &["cat.JPG", "Cats/"]].concat());
    assert_eq!(completed(".")[..], [".cat.jpg", ".hidden/"]);
    assert_eq!(completed("x"), [""; 0]);
    assert_eq!(list(&format!("{folder}missing/")), [""; 0]);
    assert_eq!(split("./My Photos/ca"), Some(("./My Photos/", "ca")));
    assert_eq!(split("ca"), None);
  }
}
