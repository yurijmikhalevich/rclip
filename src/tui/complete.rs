//! Completes the path at the end of a search term from the files on disk.

/// The paths that `path` completes to: the folders and the image files rclip indexes in its folder whose names start
/// with the rest of it, ignoring case, sorted by name. A folder ends with a separator, as `path`'s folder does. Hidden
/// files and folders are listed only for a name that starts with a dot.
pub fn completions(path: &str) -> Vec<String> {
  let separators: &[char] = if cfg!(windows) { &['/', '\\'] } else { &['/'] };
  let Some(split) = path.rfind(separators) else { return Vec::new() };
  let (folder, prefix) = path.split_at(split + 1);
  let separator = &folder[split..];
  let Ok(entries) = std::fs::read_dir(folder) else { return Vec::new() };
  let prefix = prefix.to_lowercase();
  let mut names: Vec<String> = entries
    .flatten()
    .filter_map(|entry| {
      let name = entry.file_name().into_string().ok()?;
      if !name.to_lowercase().starts_with(&prefix) || (name.starts_with('.') && !prefix.starts_with('.')) {
        return None;
      }
      // A link is completed as what it links to. Only files are images: reading a named pipe could wait forever.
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
  names.into_iter().map(|name| format!("{folder}{name}")).collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn completes_folders_and_images_ignoring_case() {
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
    let completed = |path: &str| -> Vec<String> {
      completions(&format!("{folder}{path}")).into_iter().map(|path| path[folder.len()..].to_string()).collect()
    };
    // The links are to a folder and an image, while the pipe and the broken link are left out.
    let links: &[&str] = if cfg!(unix) { &["cat-link.jpg", "cat-link/"] } else { &[] };
    assert_eq!(completed("ca"), [&["Car.heic", "cars/"][..], links, &["cat.JPG", "Cats/"]].concat());
    assert_eq!(completed("CAT"), [links, &["cat.JPG", "Cats/"]].concat());
    assert_eq!(completed(".")[..], [".cat.jpg", ".hidden/"]);
    assert_eq!(completed("x"), [""; 0]);
    assert_eq!(completed("dogs/"), [""; 0]);
    assert_eq!(completions(&format!("{folder}missing/ca")), [""; 0]);
  }
}
