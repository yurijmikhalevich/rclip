//! Completes the path at the end of a search term from the files on disk.

/// The paths that `path` completes to: the folders and the images rclip indexes in its folder whose names start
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
      // A link to a folder is completed as a folder.
      if entry.path().is_dir() {
        Some(format!("{name}{separator}"))
      } else {
        crate::walk::is_image(&name).then_some(name)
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
    let folder = format!("{}/", directory.path().to_str().unwrap());
    let completed = |path: &str| -> Vec<String> {
      completions(&format!("{folder}{path}")).into_iter().map(|path| path[folder.len()..].to_string()).collect()
    };
    assert_eq!(completed("ca"), ["Car.heic", "cars/", "cat.JPG", "Cats/"]);
    assert_eq!(completed("CAT"), ["cat.JPG", "Cats/"]);
    assert_eq!(completed(".")[..], [".cat.jpg", ".hidden/"]);
    assert_eq!(completed("x"), [""; 0]);
    assert_eq!(completed("dogs/"), [""; 0]);
    assert_eq!(completions(&format!("{folder}missing/ca")), [""; 0]);
  }
}
