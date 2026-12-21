use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub fn datadir() -> Result<PathBuf> {
  let datadir = match std::env::var_os("RCLIP_DATADIR").filter(|value| !value.is_empty()) {
    Some(datadir) => PathBuf::from(datadir),
    None => match std::env::var_os("SNAP_USER_COMMON").filter(|value| !value.is_empty()) {
      Some(common) => snap_datadir(Path::new(&common), &system_datadir()?.join("rclip"))?,
      None => system_datadir()?.join("rclip"),
    },
  };
  std::fs::create_dir_all(&datadir).with_context(|| format!("cannot create {}", datadir.display()))?;
  Ok(datadir)
}

/// A snap's home directory belongs to one revision of the snap, and snapd copies it, the index and the model
/// included, into every new revision. So the snap keeps its data in the directory that all revisions share, and
/// moves the data that earlier versions kept in the home directory there.
fn snap_datadir(common: &Path, home_datadir: &Path) -> Result<PathBuf> {
  let datadir = common.join("rclip");
  if home_datadir.exists()
    && !datadir.exists()
    && let Err(error) = std::fs::rename(home_datadir, &datadir)
    // another rclip, started at the same time, may have moved it first
    && !datadir.exists()
  {
    return Err(error).with_context(|| format!("cannot move {} to {}", home_datadir.display(), datadir.display()));
  }
  Ok(datadir)
}

fn system_datadir() -> Result<PathBuf> {
  system_datadir_in(&std::env::home_dir().context("cannot determine the home directory")?)
}

fn system_datadir_in(home: &Path) -> Result<PathBuf> {
  // On a Synology NAS without the User Home service, the home directory is a link to nowhere, and creating the data
  // directory in it fails with "File exists". Any other problem with the home directory is left to that error.
  if let Err(error) = std::fs::metadata(home)
    && error.kind() == std::io::ErrorKind::NotFound
  {
    bail!("the home directory {}, where rclip keeps the model and index, doesn't exist", home.display());
  }
  Ok(if cfg!(windows) {
    home.join("AppData").join("Roaming")
  } else if cfg!(target_os = "macos") {
    home.join("Library").join("Application Support")
  } else {
    home.join(".local").join("share")
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[cfg(unix)]
  #[test]
  fn reports_a_home_directory_that_links_to_nowhere() {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    std::os::unix::fs::symlink(directory.path().join("missing"), &home).unwrap();
    let error = system_datadir_in(&home).unwrap_err().to_string();
    assert_eq!(
      error,
      format!("the home directory {}, where rclip keeps the model and index, doesn't exist", home.display())
    );
  }

  #[test]
  fn moves_the_data_from_the_snaps_home_directory_once() {
    let directory = tempfile::tempdir().unwrap();
    let (common, home_datadir) = (directory.path().join("common"), directory.path().join("home/.local/share/rclip"));
    std::fs::create_dir_all(&common).unwrap();
    std::fs::create_dir_all(&home_datadir).unwrap();
    std::fs::write(home_datadir.join("db.sqlite3"), "index").unwrap();

    let datadir = snap_datadir(&common, &home_datadir).unwrap();
    assert_eq!(datadir, common.join("rclip"));
    assert_eq!(std::fs::read_to_string(datadir.join("db.sqlite3")).unwrap(), "index");
    assert!(!home_datadir.exists());

    // reverting to a revision that predates the move and refreshing again brings back that revision's home data
    std::fs::create_dir_all(&home_datadir).unwrap();
    std::fs::write(home_datadir.join("db.sqlite3"), "older index").unwrap();
    snap_datadir(&common, &home_datadir).unwrap();
    assert_eq!(std::fs::read_to_string(datadir.join("db.sqlite3")).unwrap(), "index");
  }
}
