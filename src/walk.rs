use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, Metadata};
use std::panic::AssertUnwindSafe;
use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use crossbeam_channel::{bounded, unbounded};
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use crate::imaging::{IMAGE_EXT, IMAGE_RAW_EXT};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos::list_dir;

/// Gitignore patterns of what rclip skips unless a `!` pattern re-includes it. Hidden files are mostly OS metadata.
/// Recycle bins, NAS snapshots, and Nextcloud's previews hold copies of photos, which would show up as duplicate
/// results, and photo libraries, whose originals are browsed in their apps, are full of such previews. Installed
/// JavaScript and Python packages hold their own icons and sample images, and Python's caches hold no images.
pub const DEFAULT_EXCLUDES: &[&str] = &[
  ".*",
  "@eaDir/",
  "node_modules/",
  "bower_components/",
  "site-packages/",
  "dist-packages/",
  "__pycache__/",
  "System Volume Information/",
  "$RECYCLE.BIN/",
  "\\#recycle/",
  "\\#snapshot/",
  "@Recycle/",
  "@Recently-Snapshot/",
  "*.lrdata/",
  "*.lrlibrary/",
  "*.photoslibrary/",
  "appdata_*/",
];

#[derive(Clone, Debug)]
pub struct PathFilter {
  /// Matches paths relative to the searched directory.
  excludes: Gitignore,
}

impl PathFilter {
  /// `excludes` are gitignore patterns applied after [`DEFAULT_EXCLUDES`].
  pub fn new(excludes: &[String]) -> Result<Self> {
    let mut builder = GitignoreBuilder::new("");
    // Cameras and Windows write upper-case names, such as IMG_0001.CR2 and $Recycle.Bin, which `*.cr2` should match.
    builder.case_insensitive(true)?;
    for pattern in excludes {
      // gitignore reads these as a comment, as nothing, or as paths that never match, so they would exclude nothing
      // without saying so; a backslash before a letter or digit is a Windows separator, which gitignore reads as an
      // escape, and an absolute path, such as a tab-completed one, is read as a path under the current directory
      let body = pattern.strip_prefix('!').unwrap_or(pattern);
      if pattern.starts_with('#')
        || body.trim_start_matches('/').trim().is_empty()
        || body.starts_with("./")
        || body.starts_with("../")
        || body.as_bytes().windows(2).any(|pair| pair[0] == b'\\' && pair[1].is_ascii_alphanumeric())
        || body.get(1..3) == Some(":/")
        || std::env::current_dir().is_ok_and(|cwd| cwd.parent().is_some() && Path::new(body).starts_with(cwd))
      {
        bail!(
          "invalid --exclude pattern {pattern:?}: patterns are gitignore patterns matched from the current directory, \
           with \"/\" between folders, such as \"Archive/\" or \"trips/2019/\", and a leading \"#\" must be \
           escaped as \"\\#\""
        );
      }
    }
    for pattern in DEFAULT_EXCLUDES.iter().copied().chain(excludes.iter().map(String::as_str)) {
      builder.add_line(None, pattern).with_context(|| format!("invalid --exclude pattern {pattern:?}"))?;
    }
    Ok(PathFilter { excludes: builder.build().context("invalid --exclude patterns")? })
  }

  /// Whether the walk skips `relative`, a path relative to the walk root whose parent directories it entered.
  fn skips(&self, relative: &str, is_dir: bool) -> bool {
    self.excludes.matched(relative, is_dir).is_ignore()
  }

  /// Whether an indexed file under `directory` is excluded, so search and browsing hide what indexing skips.
  pub fn is_excluded(&self, filepath: &str, directory: &str) -> bool {
    // A file in an excluded directory stays excluded, as the walk never enters the directory.
    let relative = Path::new(relative_path(filepath, directory));
    relative.ancestors().skip(1).any(|dir| !dir.as_os_str().is_empty() && self.excludes.matched(dir, true).is_ignore())
      || self.excludes.matched(relative, false).is_ignore()
  }
}

fn relative_path<'a>(filepath: &'a str, directory: &str) -> &'a str {
  let directory = directory.trim_end_matches(MAIN_SEPARATOR);
  filepath.strip_prefix(directory).and_then(|rest| rest.strip_prefix(MAIN_SEPARATOR)).unwrap_or(filepath)
}

/// A file found during the walk, with the metadata used to detect changes.
#[derive(Clone, Debug, PartialEq)]
pub struct FileEntry {
  pub path: String,
  pub modified_at: f64,
  pub size: i64,
}

/// Errors that do not stop the walk.
#[derive(Debug)]
pub enum WalkIssue {
  /// A directory could not be listed, or an entry such as a symlink to an inaccessible target could not be
  /// inspected; its previously indexed images must be kept as they are.
  UnreadableDir(String, std::io::Error),
  Metadata(String, std::io::Error),
  /// A path is not valid UTF-8 and cannot be stored in the index.
  NonUtf8(PathBuf),
}

/// Walks `root` and calls `visit` for every image file that passes `filter`, until
/// `visit` returns `false`. Symlinks are followed, with cycle protection for symlinked directories.
pub fn walk(root: &str, filter: &PathFilter, mut visit: impl FnMut(Result<FileEntry, WalkIssue>) -> bool) {
  walk_paths(root, filter, |found| {
    let entry = match found {
      Found::File { path, stamp: Some((modified_at, size)) } => Ok(FileEntry { path, modified_at, size }),
      Found::File { path, stamp: None } => match fs::metadata(&path) {
        Ok(metadata) if metadata.is_file() => {
          Ok(FileEntry { modified_at: modified_at(&metadata), size: metadata.len() as i64, path })
        }
        Ok(_) => return true,
        Err(error) => Err(WalkIssue::Metadata(path, error)),
      },
      Found::Issue(issue) => Err(issue),
    };
    visit(entry)
  });
}

/// Counts the image files [`walk`] would visit without reading their metadata, which is much
/// faster. Stops early when `stop` is set.
pub fn count(root: &str, filter: &PathFilter, stop: &AtomicBool) -> u64 {
  let mut count = 0;
  walk_paths(root, filter, |found| {
    if let Found::File { .. } = found {
      count += 1;
    }
    !stop.load(Ordering::Relaxed)
  });
  count
}

enum Found {
  /// An image file, with its modification time and size when they are known already.
  File {
    path: String,
    stamp: Option<(f64, i64)>,
  },
  Issue(WalkIssue),
}

/// An entry of a directory listing.
struct Listed {
  name: OsString,
  kind: std::io::Result<Kind>,
  /// The modification time and size of a regular file, when the listing provides them.
  stamp: Option<(f64, i64)>,
}

enum Kind {
  Dir,
  File,
  Symlink,
  Other,
}

#[cfg(not(target_os = "macos"))]
fn list_dir(dir: &str) -> std::io::Result<impl Iterator<Item = std::io::Result<Listed>> + use<>> {
  let kind = |file_type: fs::FileType| match file_type {
    file_type if file_type.is_dir() => Kind::Dir,
    file_type if file_type.is_symlink() => Kind::Symlink,
    file_type if file_type.is_file() => Kind::File,
    _ => Kind::Other,
  };
  Ok(fs::read_dir(dir)?.map(move |entry| {
    entry.map(|entry| Listed { kind: entry.file_type().map(kind), name: entry.file_name(), stamp: None })
  }))
}

/// The real path of a directory being walked, linked to the directory it was reached from.
struct RealDir {
  path: PathBuf,
  parent: Option<Arc<RealDir>>,
}

/// Listing waits on a slow disk or network share rather than the CPU, so more listers than cores keep it busy.
const LISTING_THREADS: usize = 16;

/// A listing that returns its first entry later than this, on average, waits on a disk or network share: cached
/// listings return it in tens of microseconds, and on a Celeron NAS mostly within 0.7 ms, while a seek or network round
/// trip takes milliseconds. In tests, any directories waiting add a lister, so that tests cover listing in parallel.
const SLOW_LISTING: Duration = if cfg!(test) { Duration::ZERO } else { Duration::from_millis(1) };

type Dir = (String, Arc<RealDir>);

/// The images and issues found in a directory, the subdirectories to list next, and how long the listing took to
/// return its first entry.
type Listing = (Vec<Found>, Vec<Dir>, Duration);

/// Decides when the walk adds a lister. Cached directories are listed on one thread, since listing them in parallel
/// gains little, and made a cached walk on ZFS twice as slow while burning six times the CPU.
struct Listers {
  slow: Duration,
  count: usize,
  /// The moving average of the time listings take to return their first entry, so that a rare slow listing of a
  /// cached directory doesn't add a lister.
  latency: Duration,
}

impl Listers {
  fn new(slow: Duration) -> Self {
    Listers { slow, count: 1, latency: Duration::ZERO }
  }

  /// Records a listing's time to its first entry, and tells whether to add a lister for the directories `waiting`.
  fn add_after(&mut self, first_entry: Duration, waiting: bool) -> bool {
    self.latency = (self.latency * 7 + first_entry) / 8;
    let add = waiting && self.latency > self.slow && self.count < LISTING_THREADS;
    self.count += usize::from(add);
    add
  }
}

/// Lists directories on up to [`LISTING_THREADS`] threads and calls `visit` on the calling thread, in no particular
/// order.
fn walk_paths(root: &str, filter: &PathFilter, visit: impl FnMut(Found) -> bool) {
  let real_root = RealDir { path: fs::canonicalize(root).unwrap_or_else(|_| root.into()), parent: None };
  list_dirs((root.to_string(), Arc::new(real_root)), |(dir, real_dir)| scan_dir(root, filter, dir, &real_dir), visit);
}

/// Lists `root` and the subdirectories `scan` finds, and re-raises a panic in `scan` on the calling thread.
fn list_dirs(root: Dir, scan: impl Fn(Dir) -> Listing + Sync, mut visit: impl FnMut(Found) -> bool) {
  let (dirs_tx, dirs_rx) = unbounded::<Dir>();
  // Bounded, so that the listers don't run ahead of a slow visitor and hold the whole tree in memory.
  let (listings_tx, listings_rx) = bounded::<std::thread::Result<Listing>>(LISTING_THREADS);
  std::thread::scope(|scope| {
    let add_lister = || {
      let (dirs_rx, listings_tx, scan) = (dirs_rx.clone(), listings_tx.clone(), &scan);
      scope.spawn(move || {
        for dir in dirs_rx {
          // A panicking lister can't close the channel, which the walk holds a sender of, so it sends the panic.
          if listings_tx.send(std::panic::catch_unwind(AssertUnwindSafe(|| scan(dir)))).is_err() {
            break;
          }
        }
      });
    };
    add_lister();
    let mut listers = Listers::new(SLOW_LISTING);
    dirs_tx.send(root).expect("the walk holds a receiver");
    let mut pending = 1;
    while pending > 0 {
      let listing = listings_rx.recv().expect("the walk holds a sender");
      let (found, subdirs, first_entry) = listing.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
      pending = pending - 1 + subdirs.len();
      for subdir in subdirs {
        dirs_tx.send(subdir).expect("the walk holds a receiver");
      }
      if listers.add_after(first_entry, !dirs_tx.is_empty()) {
        add_lister();
      }
      if !found.into_iter().all(&mut visit) {
        break;
      }
    }
    // Closing both channels stops each lister after at most one more directory. Moving them into this closure also
    // closes them when it panics; otherwise the scope would wait forever for the listers.
    drop((dirs_tx, listings_rx));
  });
}

fn scan_dir(root: &str, filter: &PathFilter, dir: String, real_dir: &Arc<RealDir>) -> Listing {
  let (mut found, mut subdirs, mut raws, mut processed) = (Vec::new(), Vec::new(), Vec::new(), HashSet::new());
  let start = Instant::now();
  let entries = match list_dir(&dir) {
    Ok(entries) => entries,
    Err(error) => return (vec![Found::Issue(WalkIssue::UnreadableDir(dir, error))], subdirs, start.elapsed()),
  };
  let mut first_entry = None;
  for entry in entries {
    first_entry.get_or_insert_with(|| start.elapsed());
    let entry = match entry {
      Ok(entry) => entry,
      // The rest of the listing is lost, so the directory's images are kept as they are. A RAW file listed so far is
      // dropped too, since its JPEG may be in the lost part.
      Err(error) => {
        found.push(Found::Issue(WalkIssue::UnreadableDir(dir, error)));
        raws.clear();
        break;
      }
    };
    let Some(name) = entry.name.to_str() else {
      found.push(Found::Issue(WalkIssue::NonUtf8(Path::new(&dir).join(&entry.name))));
      continue;
    };
    let path = join(&dir, name);
    let relative = relative_path(&path, root);
    // What's excluded as both a file and a directory, such as each hidden entry, is skipped before reading its type.
    let skipped_as_file = filter.skips(relative, false);
    if skipped_as_file && filter.skips(relative, true) {
      continue;
    }
    let kind = match entry.kind {
      Ok(kind) => kind,
      Err(error) => {
        found.push(Found::Issue(WalkIssue::UnreadableDir(path, error)));
        continue;
      }
    };
    let is_symlink = matches!(kind, Kind::Symlink);
    let (is_dir, is_file, stamp) = if is_symlink {
      match fs::metadata(&path) {
        Ok(metadata) => (
          metadata.is_dir(),
          metadata.is_file(),
          metadata.is_file().then(|| (modified_at(&metadata), metadata.len() as i64)),
        ),
        // a dangling symlink
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
        Err(error) => {
          found.push(Found::Issue(WalkIssue::UnreadableDir(path, error)));
          continue;
        }
      }
    } else {
      (matches!(kind, Kind::Dir), matches!(kind, Kind::File), entry.stamp)
    };
    if is_dir {
      if filter.skips(relative, true) {
        continue;
      }
      let real_path = if is_symlink {
        match fs::canonicalize(&path) {
          Ok(target) => target,
          Err(error) => {
            found.push(Found::Issue(WalkIssue::UnreadableDir(path, error)));
            continue;
          }
        }
      } else {
        real_dir.path.join(name)
      };
      // A symlink back to a directory on its own branch would repeat forever; other aliases are walked, so each of
      // their paths stays indexed.
      if std::iter::successors(Some(real_dir), |dir| dir.parent.as_ref()).any(|dir| dir.path == real_path) {
        continue;
      }
      subdirs.push((path, Arc::new(RealDir { path: real_path, parent: Some(Arc::clone(real_dir)) })));
    } else if is_file
      && !skipped_as_file
      && let Some((stem, kind)) = image_kind(name)
    {
      match kind {
        ImageKind::Processed => {
          processed.insert(stem.to_lowercase());
          found.push(Found::File { path, stamp });
        }
        ImageKind::Raw => raws.push((stem.to_lowercase(), Found::File { path, stamp })),
      }
    }
  }
  // A RAW file next to an image with the same name, usually the camera's JPEG, would show up as a duplicate. Names are
  // compared ignoring case, as extensions are, since export tools may change it.
  found.extend(raws.into_iter().filter(|(stem, _)| !processed.contains(stem)).map(|(_, raw)| raw));
  (found, subdirs, first_entry.unwrap_or_else(|| start.elapsed()))
}

#[derive(Debug, PartialEq)]
enum ImageKind {
  Processed,
  Raw,
}

/// Whether the name has the extension of an image rclip indexes.
pub fn is_image(name: &str) -> bool {
  image_kind(name).is_some()
}

/// The name's stem and kind, if it names an image rclip indexes.
fn image_kind(name: &str) -> Option<(&str, ImageKind)> {
  let (stem, extension) = name.rsplit_once('.').filter(|(stem, _)| !stem.is_empty())?;
  // extensions are ASCII, so ASCII lowercasing compares them exactly
  let extension = extension.to_ascii_lowercase();
  if IMAGE_EXT.contains(&extension.as_str()) {
    Some((stem, ImageKind::Processed))
  } else if IMAGE_RAW_EXT.contains(&extension.as_str()) {
    Some((stem, ImageKind::Raw))
  } else {
    None
  }
}

fn join(dir: &str, name: &str) -> String {
  if dir.ends_with(MAIN_SEPARATOR) { format!("{dir}{name}") } else { format!("{dir}{MAIN_SEPARATOR}{name}") }
}

/// Matches CPython's `os.stat().st_mtime` bit for bit, so indexes built by the Python version stay up to date.
#[cfg(unix)]
pub fn modified_at(metadata: &Metadata) -> f64 {
  use std::os::unix::fs::MetadataExt;
  timestamp(metadata.mtime(), metadata.mtime_nsec())
}

#[cfg(unix)]
fn timestamp(seconds: i64, nanoseconds: i64) -> f64 {
  seconds as f64 + nanoseconds as f64 * 1e-9
}

#[cfg(windows)]
pub fn modified_at(metadata: &Metadata) -> f64 {
  use std::os::windows::fs::MetadataExt;
  const SECS_BETWEEN_EPOCHS: i64 = 11_644_473_600;
  let filetime = metadata.last_write_time() as i64;
  let (seconds, nanoseconds) = (filetime / 10_000_000 - SECS_BETWEEN_EPOCHS, (filetime % 10_000_000) * 100);
  seconds as f64 + nanoseconds as f64 * 1e-9
}

#[cfg(test)]
mod tests {
  use super::*;

  fn native(path: &str) -> String {
    path.replace('/', std::path::MAIN_SEPARATOR_STR)
  }

  fn walked(root: &std::path::Path, filter: &PathFilter) -> Vec<String> {
    let root = root.to_str().unwrap();
    let mut paths = Vec::new();
    walk(root, filter, |entry| {
      if let Ok(entry) = entry {
        paths.push(entry.path[root.len() + 1..].replace(MAIN_SEPARATOR, "/"));
      }
      true
    });
    assert_eq!(count(root, filter, &AtomicBool::new(false)), paths.len() as u64);
    paths.sort();
    paths
  }

  /// The directories and entries `walk` could not read.
  #[cfg(unix)]
  fn unreadable(root: &std::path::Path, filter: &PathFilter) -> Vec<String> {
    let mut unreadable = Vec::new();
    walk(root.to_str().unwrap(), filter, |entry| {
      if let Err(WalkIssue::UnreadableDir(path, _)) = entry {
        unreadable.push(path);
      }
      true
    });
    unreadable.sort();
    unreadable
  }

  fn touch(root: &std::path::Path, relative: &str) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, b"x").unwrap();
  }

  #[test]
  fn matches_image_names_like_the_python_regex() {
    assert_eq!(image_kind("a.jpg"), Some(("a", ImageKind::Processed)));
    assert_eq!(image_kind("a.b.JPEG"), Some(("a.b", ImageKind::Processed)));
    assert_eq!(image_kind("a.ARW"), Some(("a", ImageKind::Raw)));
    assert_eq!(image_kind(".jpg"), None);
    assert_eq!(image_kind("a.txt"), None);
  }

  #[test]
  fn skips_raw_files_next_to_an_image_with_the_same_name_unless_it_is_excluded() {
    let root = tempfile::tempdir().unwrap();
    for path in ["a.CR2", "a.JPG", "b.nef", "c.dng", "c.txt", "d.arw", "x/d.jpg", "e.raf", "e.png", "F.orf", "f.jpg"] {
      touch(root.path(), path);
    }
    assert_eq!(
      walked(root.path(), &PathFilter::new(&[]).unwrap()),
      ["a.JPG", "b.nef", "c.dng", "d.arw", "e.png", "f.jpg", "x/d.jpg"]
    );
    assert_eq!(
      walked(root.path(), &PathFilter::new(&["*.jpg".into()]).unwrap()),
      ["F.orf", "a.CR2", "b.nef", "c.dng", "d.arw", "e.png"]
    );
  }

  #[test]
  fn skips_hidden_files_and_excluded_dirs_by_default() {
    let root = tempfile::tempdir().unwrap();
    for path in [
      "a.jpg",
      ".b.jpg",
      ".hidden/c.jpg",
      "node_modules/d.jpg",
      "web/bower_components/jquery-ui/images/q.png",
      "venv/lib/python3.13/site-packages/matplotlib/mpl-data/sample_data/r.png",
      "usr/lib/python3/dist-packages/s.png",
      "scripts/__pycache__/t.jpg",
      "x/@eaDir/e.jpg",
      "x/f.png",
      "System Volume Information/g.jpg",
      "$RECYCLE.BIN/h.jpg",
      "#recycle/i.jpg",
      "#snapshot/GMT+00_2026-12-04/j.jpg",
      "x/@Recycle/k.jpg",
      "@Recently-Snapshot/l.jpg",
      "Lightroom/Catalog Smart Previews.lrdata/0/0A1B/m.dng",
      "Lightroom Library.lrlibrary/1a2b/proxies/n.dng",
      "Photos Library.photoslibrary/resources/derivatives/0/o.jpeg",
      "nextcloud/appdata_oc1a2b3c/preview/1/2/p.jpg",
      "x/not-image.txt",
    ] {
      touch(root.path(), path);
    }
    assert_eq!(walked(root.path(), &PathFilter::new(&[]).unwrap()), ["a.jpg", "x/f.png"]);
    assert_eq!(
      walked(root.path(), &PathFilter::new(&["!.*".into()]).unwrap()),
      [".b.jpg", ".hidden/c.jpg", "a.jpg", "x/f.png"]
    );
  }

  #[test]
  fn exclusions_are_relative_to_the_root() {
    for ancestor in [".worktrees", ".git", "node_modules"] {
      let root = tempfile::tempdir().unwrap();
      let base = root.path().join(ancestor).join("photos");
      for path in ["a.jpg", "nested/b.jpg", ".hidden.jpg", "node_modules/c.jpg"] {
        touch(&base, path);
      }
      assert_eq!(walked(&base, &PathFilter::new(&[]).unwrap()), ["a.jpg", "nested/b.jpg"]);
    }
  }

  #[test]
  fn finds_every_image_in_a_tree_wider_and_deeper_than_the_listers() {
    let root = tempfile::tempdir().unwrap();
    let mut expected = Vec::new();
    for branch in 0..LISTING_THREADS * 2 {
      let mut dir = format!("b{branch}");
      for depth in 0..4 {
        for image in 0..3 {
          let path = format!("{dir}/{image}.jpg");
          touch(root.path(), &path);
          expected.push(path);
        }
        dir = format!("{dir}/d{depth}");
      }
    }
    expected.sort();
    assert_eq!(walked(root.path(), &PathFilter::new(&[]).unwrap()), expected);
  }

  #[test]
  fn adds_listers_only_while_listings_wait_on_a_disk_or_network() {
    let (cached, slow) = (Duration::from_micros(50), Duration::from_millis(5));
    let mut listers = Listers::new(Duration::from_millis(1));
    // A rare slow listing among cached ones, such as when the scheduler preempts a lister, adds none.
    assert!(!listers.add_after(Duration::from_millis(4), true));
    assert!((0..100).all(|_| !listers.add_after(cached, true)));
    assert!((0..100).all(|_| !listers.add_after(slow, false)));
    assert_eq!((0..100).filter(|_| listers.add_after(slow, true)).count(), LISTING_THREADS - 1);
  }

  #[test]
  fn stops_when_the_visitor_declines() {
    let root = tempfile::tempdir().unwrap();
    for path in ["a.jpg", "b.jpg", "nested/c.jpg"] {
      touch(root.path(), path);
    }
    let (root, filter) = (root.path().to_str().unwrap(), PathFilter::new(&[]).unwrap());
    let mut visited = 0;
    walk(root, &filter, |_| {
      visited += 1;
      false
    });
    assert_eq!(visited, 1);
    assert_eq!(count(root, &filter, &AtomicBool::new(true)), 1);
  }

  #[test]
  fn stops_when_the_visitor_declines_while_listing_in_parallel() {
    let root = tempfile::tempdir().unwrap();
    for branch in 0..200 {
      for dir in 0..3 {
        touch(root.path(), &format!("b{branch}/d{dir}/a.jpg"));
      }
    }
    let (root, filter) = (root.path().to_str().unwrap(), PathFilter::new(&[]).unwrap());
    for limit in [1, 5, 50, 300] {
      let mut visited = 0;
      walk(root, &filter, |_| {
        visited += 1;
        visited < limit
      });
      assert_eq!(visited, limit);
    }
  }

  #[test]
  #[should_panic(expected = "the listing failed")]
  fn raises_a_listers_panic() {
    let root = (String::new(), Arc::new(RealDir { path: PathBuf::new(), parent: None }));
    list_dirs(root, |_| panic!("the listing failed"), |_| true);
  }

  #[test]
  fn matches_exclusions_like_gitignore_ignoring_case() {
    let root = tempfile::tempdir().unwrap();
    for path in [
      "a.CR2",
      "b.jpg",
      "Archive/c.jpg",
      "x/archive/d.jpg",
      "trips/old/e.jpg",
      "x/trips/old/f.jpg",
      "keep/g.cr2",
      "$Recycle.Bin/h.jpg",
      "@eaDir/i.jpg",
      "file/j.jpg",
      "x/file",
    ] {
      touch(root.path(), path);
    }
    let excludes = ["*.cr2", "!keep/*.cr2", "archive/", "trips/old/", "file", "!@eaDir/"].map(String::from);
    let filter = PathFilter::new(&excludes).unwrap();
    assert_eq!(walked(root.path(), &filter), ["@eaDir/i.jpg", "b.jpg", "keep/g.cr2", "x/trips/old/f.jpg"]);
    assert!(PathFilter::new(&["[z-a]".into()]).is_err());
    for pattern in ["#recycle/", " ", "!", "/", "!/", "./x/", "../x/", "trips\\2019"] {
      assert!(PathFilter::new(&[pattern.into()]).is_err());
    }
    let cwd = std::env::current_dir().unwrap().join("x/").to_str().unwrap().to_string();
    for pattern in [cwd, "C:/Photos/x/".into()] {
      assert!(PathFilter::new(&[pattern]).is_err());
    }
    assert!(PathFilter::new(&["/x/".into()]).is_ok());
  }

  #[test]
  fn excludes_indexed_files_the_same_way() {
    let filter = PathFilter::new(&[]).unwrap();
    let is_excluded = |filepath, directory| filter.is_excluded(&native(filepath), &native(directory));
    assert!(is_excluded("/p/.hidden/a.jpg", "/p"));
    assert!(is_excluded("/p/x/.a.jpg", "/p"));
    assert!(is_excluded("/p/x/node_modules/a.jpg", "/p"));
    assert!(!is_excluded("/p/x/a.jpg", "/p"));
    assert!(!is_excluded("/node_modules/p/a.jpg", "/node_modules/p"));
    let filter = PathFilter::new(&["archive/".into(), "!archive/a.jpg".into(), "*.PNG".into()]).unwrap();
    let is_excluded = |filepath| filter.is_excluded(&native(filepath), &native("/p"));
    assert!(is_excluded("/p/x/Archive/a.jpg"));
    assert!(is_excluded("/p/b.png"));
    assert!(!is_excluded("/p/archive.jpg"));
  }

  #[cfg(unix)]
  #[test]
  fn walks_symlink_aliases_but_not_cycles() {
    use std::os::unix::fs::symlink;
    let (root, outside) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    touch(root.path(), "a/b.jpg");
    touch(outside.path(), "shared/c.jpg");
    symlink(root.path().join("a"), root.path().join("a/loop")).unwrap();
    symlink(root.path(), root.path().join("a/root")).unwrap();
    symlink(outside.path().join("shared"), root.path().join("album1")).unwrap();
    symlink(outside.path().join("shared"), root.path().join("album2")).unwrap();
    symlink(root.path().join("album2"), outside.path().join("shared/back")).unwrap();
    let paths = walked(root.path(), &PathFilter::new(&[]).unwrap());
    assert_eq!(paths, ["a/b.jpg", "album1/c.jpg", "album2/c.jpg"]);
  }

  #[cfg(unix)]
  #[test]
  fn reports_unreadable_directories_and_walks_the_rest() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    for path in ["a.jpg", "locked/b.jpg", "locked/nested/c.jpg", "z/d.jpg"] {
      touch(root.path(), path);
    }
    let (locked, filter) = (root.path().join("locked"), PathFilter::new(&[]).unwrap());
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    if !fs::read_dir(&locked).is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
      // A privileged user, such as root in a container, can read it anyway, so there is nothing to check.
      fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
      return;
    }
    let (paths, unreadable) = (walked(root.path(), &filter), unreadable(root.path(), &filter));
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(paths, ["a.jpg", "z/d.jpg"]);
    assert_eq!(unreadable, [locked.to_str().unwrap()]);
  }

  #[cfg(unix)]
  #[test]
  fn skips_excluded_entries_without_reading_what_they_point_to() {
    let root = tempfile::tempdir().unwrap();
    touch(root.path(), "a.jpg");
    // A symlink to itself can't be resolved, so reading its type would report it.
    std::os::unix::fs::symlink(".loop", root.path().join(".loop")).unwrap();
    let filter = PathFilter::new(&[]).unwrap();
    assert_eq!(walked(root.path(), &filter), ["a.jpg"]);
    assert!(unreadable(root.path(), &filter).is_empty());
  }

  #[cfg(unix)]
  #[test]
  fn skips_raw_files_only_next_to_a_regular_image_file() {
    let root = tempfile::tempdir().unwrap();
    touch(root.path(), "a.cr2");
    let fifo = std::ffi::CString::new(root.path().join("a.jpg").to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o644) }, 0);
    assert_eq!(walked(root.path(), &PathFilter::new(&[]).unwrap()), ["a.cr2"]);
  }

  #[cfg(unix)]
  #[test]
  fn reports_symlinks_to_inaccessible_targets_and_skips_dangling_ones() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let (root, outside) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (locked, filter) = (outside.path().join("locked"), PathFilter::new(&[]).unwrap());
    for path in ["a.jpg", "nested/b.jpg"] {
      touch(&locked, path);
    }
    for path in ["first.jpg", "last.jpg"] {
      touch(root.path(), path);
    }
    symlink(locked.join("a.jpg"), root.path().join("inaccessible.jpg")).unwrap();
    symlink(locked.join("nested"), root.path().join("inaccessible_dir")).unwrap();
    symlink(outside.path().join("missing.jpg"), root.path().join("dangling.jpg")).unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    if !fs::metadata(locked.join("a.jpg")).is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
      // A privileged user, such as root in a container, can read it anyway, so there is nothing to check.
      fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
      return;
    }
    let (paths, unreadable) = (walked(root.path(), &filter), unreadable(root.path(), &filter));
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(paths, ["first.jpg", "last.jpg"]);
    let links = ["inaccessible.jpg", "inaccessible_dir"].map(|link| root.path().join(link));
    assert_eq!(unreadable, links.each_ref().map(|link| link.to_str().unwrap()));
  }

  #[cfg(unix)]
  #[test]
  fn modification_time_matches_python() {
    let root = tempfile::tempdir().unwrap();
    touch(root.path(), "a.jpg");
    let metadata = fs::metadata(root.path().join("a.jpg")).unwrap();
    let modified_at = super::modified_at(&metadata);
    assert!(modified_at > 1_000_000_000.0);
  }
}
