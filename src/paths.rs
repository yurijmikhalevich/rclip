use std::path::PathBuf;

use anyhow::{Context, Result};

pub fn datadir() -> Result<PathBuf> {
  let datadir = match std::env::var_os("RCLIP_DATADIR").filter(|value| !value.is_empty()) {
    Some(datadir) => PathBuf::from(datadir),
    None => system_datadir()?.join("rclip"),
  };
  std::fs::create_dir_all(&datadir).with_context(|| format!("cannot create {}", datadir.display()))?;
  Ok(datadir)
}

fn system_datadir() -> Result<PathBuf> {
  let home = std::env::home_dir().context("cannot determine the home directory")?;
  Ok(if cfg!(windows) {
    home.join("AppData").join("Roaming")
  } else if cfg!(target_os = "macos") {
    home.join("Library").join("Application Support")
  } else {
    home.join(".local").join("share")
  })
}
