//! Friendlier errors for the confined Snap package.

use std::path::{Component, Path, PathBuf};

pub fn is_snap() -> bool {
  std::env::var_os("SNAP").is_some_and(|value| !value.is_empty())
}

pub fn permission_error(directory: &str, symlink: Option<&str>, is_current_directory: bool) -> String {
  let Some(home) = std::env::var("SNAP_REAL_HOME").ok().filter(|home| !home.is_empty()) else {
    return "SNAP_REAL_HOME environment variable is not set. Please, report the issue to the rclip project on \
      GitHub https://github.com/yurijmikhalevich/rclip/issues."
      .into();
  };
  home_permission_error(&home, directory, symlink, is_current_directory)
}

fn home_permission_error(home: &str, directory: &str, symlink: Option<&str>, is_current_directory: bool) -> String {
  let directory_description = if is_current_directory { "the current directory" } else { directory };
  let path_info = match symlink {
    Some(symlink) if symlink != directory => format!("symlink {symlink} which points to {directory_description}"),
    _ => directory_description.to_string(),
  };
  let is_under =
    |root: &str| directory == root || directory.starts_with(&format!("{root}{}", std::path::MAIN_SEPARATOR));
  // the home interface never grants hidden files and folders, so connecting it wouldn't help
  let is_hidden = Path::new(directory).strip_prefix(home).is_ok_and(|relative| {
    relative.components().any(|component| component.as_os_str().to_string_lossy().starts_with('.'))
  });
  if is_hidden {
    return format!(
      "rclip doesn't have access to {path_info}. rclip installed with snap cannot access hidden folders in the home \
      directory. To search them, install rclip another way: https://github.com/yurijmikhalevich/rclip#linux."
    );
  }
  if is_under(home) {
    return format!(
      "rclip doesn't have access to {path_info}. You can resolve this issue by running:\n\n\
      \tsudo snap connect rclip:home\n\n\
      This command will grant rclip the necessary access to the home directory. Afterward, you can try again."
    );
  }
  // the roots the removable-media interface grants
  if let Some(root) = ["/media", "/run/media", "/mnt"].into_iter().find(|root| is_under(root)) {
    return format!(
      "rclip doesn't have access to {path_info}. You can resolve this issue by running:\n\n\
      \tsudo snap connect rclip:removable-media\n\n\
      This command will grant rclip the necessary access to the \"{root}\" directory. Afterward, you can try again."
    );
  }
  "rclip installed with snap cannot access files outside of the home, \"/media\", \"/run/media\", or \"/mnt\" \
  directories. If you want to use rclip elsewhere, file an issue in the rclip project on GitHub \
  https://github.com/yurijmikhalevich/rclip/issues, describe your use case, and consider alternative rclip \
  installation options https://github.com/yurijmikhalevich/rclip#linux."
    .into()
}

/// Exits with an explanation when the snap cannot read `directory`.
pub fn check_permissions(directory: &str, is_current_directory: bool) {
  let denied = matches!(
    std::fs::read_dir(directory).and_then(|mut entries| entries.next().transpose()),
    Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied
  );
  if denied {
    exit_with_permission_error(directory, is_current_directory);
  }
}

pub fn exit_with_permission_error(directory: &str, is_current_directory: bool) -> ! {
  let symlink = Path::new(directory).is_symlink().then_some(directory);
  let realpath = symlink.map_or(directory.to_string(), link_target);
  eprintln!("{}", permission_error(&realpath, symlink, is_current_directory));
  std::process::exit(1);
}

/// Resolves a symlink; when the target can't be resolved fully, falls back to the link's target with its `..`
/// components applied lexically.
fn link_target(link: &str) -> String {
  let path = Path::new(link);
  std::fs::canonicalize(path)
    .or_else(|_| {
      std::fs::read_link(path).map(|target| {
        path.parent().unwrap_or(path).join(target).components().fold(PathBuf::new(), |mut resolved, component| {
          if component == Component::ParentDir {
            resolved.pop();
          } else {
            resolved.push(component);
          }
          resolved
        })
      })
    })
    .map_or(link.to_string(), |target| target.to_string_lossy().into())
}

#[cfg(all(test, unix))]
mod tests {
  use super::*;

  #[test]
  fn resolves_unreachable_relative_link_targets_lexically() {
    let directory = tempfile::tempdir().unwrap();
    let parent = directory.path().join("home/photos");
    std::fs::create_dir_all(&parent).unwrap();
    let link = parent.join("link");
    std::os::unix::fs::symlink("../../srv/photos", &link).unwrap();
    let expected = directory.path().join("srv/photos");
    assert_eq!(link_target(link.to_str().unwrap()), expected.to_string_lossy());
  }

  #[test]
  fn explains_that_hidden_folders_in_the_home_are_unreachable() {
    let message = home_permission_error("/home/me", "/home/me/.photos/2026", None, false);
    assert!(message.contains("cannot access hidden folders"), "{message}");
    let message = home_permission_error("/home/me", "/home/me/photos", None, false);
    assert!(message.contains("sudo snap connect rclip:home"), "{message}");
  }
}
