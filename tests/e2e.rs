//! The tests share one data directory, so the model is downloaded only once, and run one at a time, each starting
//! from an empty index.
//!
//! `RCLIP_TEST_RCLIP=<path>` tests that rclip instead of Cargo's build, as the release pipeline does for each
//! package. That rclip must be able to access the data directory: the snap, for example, sees only
//! non-hidden directories under home.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex, MutexGuard};

/// Scores may differ by this much from the snapshots: Core ML and ONNX Runtime builds produce
/// slightly different floating-point results on different machines.
const SCORE_TOLERANCE: f64 = 0.0015;

fn lock() -> MutexGuard<'static, ()> {
  static LOCK: Mutex<()> = Mutex::new(());
  LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn datadir() -> PathBuf {
  let datadir = std::env::var_os("RCLIP_TEST_DATADIR")
    .map(PathBuf::from)
    .unwrap_or_else(|| Path::new(env!("CARGO_TARGET_TMPDIR")).join("e2e-datadir"));
  std::fs::create_dir_all(&datadir).unwrap();
  datadir
}

fn fixtures() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("e2e")
}

fn test_images() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("images")
}

fn rclip() -> Command {
  Command::new(std::env::var_os("RCLIP_TEST_RCLIP").unwrap_or_else(|| env!("CARGO_BIN_EXE_rclip").into()))
}

struct Run {
  _guard: MutexGuard<'static, ()>,
  datadir: PathBuf,
}

impl Run {
  fn new() -> Self {
    let guard = lock();
    let datadir = datadir();
    std::fs::remove_file(datadir.join("db.sqlite3")).ok();
    Run { _guard: guard, datadir }
  }

  fn rclip(&self, cwd: &Path, args: &[&str]) -> Output {
    rclip().args(args).current_dir(cwd).env("RCLIP_DATADIR", &self.datadir).output().expect("rclip runs")
  }

  fn output(&self, cwd: &Path, args: &[&str]) -> (bool, String) {
    let output = self.rclip(cwd, args);
    let stdout = String::from_utf8(output.stdout).unwrap();
    let directory = format!("{}{}", cwd.display(), std::path::MAIN_SEPARATOR);
    let normalized = stdout
      .replace(&directory, "<test_images_dir>")
      .replace("./", "<test_images_dir>")
      .replace(std::path::MAIN_SEPARATOR, "/")
      .replace("\r\n", "\n");
    if !output.status.success() {
      return (false, normalized + &String::from_utf8_lossy(&output.stderr));
    }
    (true, normalized)
  }
}

#[derive(Debug)]
struct Line {
  score: Option<f64>,
  text: String,
}

fn parse(output: &str) -> Vec<Line> {
  output
    .lines()
    .map(|line| match line.split_once('\t').and_then(|(score, path)| Some((score.parse::<f64>().ok()?, path))) {
      Some((score, path)) => Line { score: Some(score), text: path.to_string() },
      None => Line { score: None, text: line.to_string() },
    })
    .collect()
}

/// Allows score differences and reordering within [`SCORE_TOLERANCE`].
fn matches(actual: &str, expected: &str) -> bool {
  let (actual, expected) = (parse(actual), parse(expected));
  let same_lines = actual.len() == expected.len()
    && actual.iter().zip(&expected).all(|(a, e)| match (a.score, e.score) {
      (Some(_), Some(_)) => true,
      (None, None) => a.text == e.text,
      _ => false,
    });
  // Near-tied results may swap places, so each result is compared with the same image's expected
  // result, and the results must remain sorted by score.
  let sorted =
    actual.windows(2).all(|pair| pair[0].score.zip(pair[1].score).is_none_or(|(above, below)| above >= below));
  let (actual, expected) = (by_image(&actual), by_image(&expected));
  same_lines && sorted && actual.iter().zip(&expected).all(|(a, e)| a.0 == e.0 && (a.1 - e.1).abs() <= SCORE_TOLERANCE)
}

/// The results keyed by the number of the output they belong to and their image, sorted by that key.
fn by_image(lines: &[Line]) -> Vec<((usize, &str), f64)> {
  let mut output = 0;
  let mut results: Vec<_> = lines
    .iter()
    .filter_map(|line| {
      output += usize::from(line.score.is_none());
      Some(((output, line.text.as_str()), line.score?))
    })
    .collect();
  results.sort_by_key(|result| result.0);
  results
}

fn assert_matches_snapshot(actual: &str, snapshot: &str) {
  let expected = std::fs::read_to_string(fixtures().join("output_snapshots").join(format!("{snapshot}.txt")))
    .unwrap()
    .replace("\r\n", "\n");
  assert!(
    matches(actual, &expected),
    "output differs from the {snapshot} snapshot:\n--- actual\n{actual}--- expected\n{expected}"
  );
}

#[test]
fn snapshots_let_near_ties_swap_but_keep_each_image_s_score() {
  let expected = "score\tfilepath\n0.500\tA\n0.499\tB\n0.498\tC\n0.300\tD\n";
  assert!(matches(expected, expected));
  assert!(matches("score\tfilepath\n0.499\tB\n0.499\tC\n0.499\tA\n0.300\tD\n", expected));
  // Every image's score moved by more than the tolerance, though the scores by position barely did.
  assert!(!matches("score\tfilepath\n0.500\tC\n0.499\tB\n0.498\tA\n0.300\tD\n", expected));
  assert!(!matches("score\tfilepath\nA\nB\nC\nD\n", expected));
  assert!(!matches("score\tfilepath\n0.300\tD\n0.500\tA\n0.499\tB\n0.498\tC\n", expected));
  assert!(!matches("score\tfilepath\n0.500\tA\n0.499\tB\n0.498\tC\n", expected));
}

fn images() -> PathBuf {
  test_images().join("formats")
}

fn nested() -> PathBuf {
  test_images().join("nested directories")
}

fn raw() -> PathBuf {
  test_images().join("raw")
}

fn results(output: &str) -> Vec<(String, f64)> {
  parse(output).into_iter().filter_map(|line| Some((line.text.trim_matches('"').to_string(), line.score?))).collect()
}

fn snapshot_test(cwd: &Path, args: &[&str], snapshot: &str) -> String {
  let run = Run::new();
  let (success, output) = run.output(cwd, args);
  assert!(success, "rclip failed:\n{output}");
  assert_matches_snapshot(&output, snapshot);
  output
}

#[test]
fn search() {
  snapshot_test(&images(), &["kitty"], "test_search");
}

/// Replaces a file with junk and puts the original back when dropped, so a failing test leaves the shared data
/// directory intact.
struct Junk {
  path: PathBuf,
  original: PathBuf,
}

impl Junk {
  fn new(path: &Path) -> Self {
    let original = path.with_file_name("original");
    std::fs::rename(path, &original).unwrap();
    std::fs::write(path, "junk").unwrap();
    Junk { path: path.to_path_buf(), original }
  }
}

impl Drop for Junk {
  fn drop(&mut self) {
    std::fs::rename(&self.original, &self.path).expect("the original file is put back");
  }
}

#[test]
fn searches_through_the_text_model_cache_and_without_a_usable_one() {
  let run = Run::new();
  let search = |args: &[&str]| {
    let (success, output) = run.output(&images(), args);
    assert!(success, "rclip failed:\n{output}");
    assert_matches_snapshot(&output, "test_search");
  };
  let model = run.datadir.join(rclip::model::download::MODEL_SUBDIR);
  let caches = || -> Vec<PathBuf> {
    std::fs::read_dir(&model)
      .into_iter()
      .flatten()
      .map(|entry| entry.unwrap().path())
      .filter(|path| path.extension().is_some_and(|extension| extension == "ort"))
      .collect()
  };
  // rclip keeps caches written for other platforms, which CI restores into the shared data directory from other runners
  for cache in caches() {
    std::fs::remove_file(cache).unwrap();
  }
  search(&["kitty"]);
  let caches = caches();
  assert_eq!(caches.len(), 1, "{caches:?}");
  {
    let _model = Junk::new(&model.join("textual.onnx"));
    search(&["--no-indexing", "kitty"]);
  }
  let _cache = Junk::new(&caches[0]);
  search(&["--no-indexing", "kitty"]);
}

#[test]
fn search_formats() {
  for (query, extension) in [
    ("tree", "webp"),
    ("boats on a lake", "png"),
    ("chess knight", "tiff"),
    ("chess pawns", "bmp"),
    ("chess queen", "gif"),
    ("duck", "jp2"),
    ("kookaburras", "pnm"),
    ("magpie", "pbm"),
    ("parrot and flowers", "pgm"),
    ("parrot looks into the camera", "ppm"),
  ] {
    let output = snapshot_test(&images(), &[query], &format!("test_search_format[{extension}]"));
    assert!(results(&output).iter().any(|(path, _)| path.contains(extension)), "{output}");
  }
}

#[cfg(any(target_os = "macos", windows))]
#[test]
fn search_heic() {
  let run = Run::new();
  let directory = test_images().join("heic");
  let indexing = String::from_utf8(run.rclip(&directory, &["bee"]).stderr).unwrap();
  // rclip decodes HEIC with the operating system's codec, which Windows doesn't always have
  if cfg!(windows) && indexing.contains("Windows has no working HEIF decoder") {
    eprintln!("skipping: Windows has no HEIC codec installed");
    return;
  }
  let (success, output) = run.output(&directory, &["--no-indexing", "bee"]);
  assert!(success, "{output}");
  let results = results(&output);
  let names: Vec<_> = results.iter().map(|(path, _)| path.trim_start_matches("<test_images_dir>")).collect();
  assert_eq!(names, ["bee.heic", "bee.jpg"], "{indexing}");
  // macOS versions decode HEIC slightly differently: in CI, macOS 26 scores it 0.002 lower than macOS 27
  assert!((results[0].1 - 0.271).abs() <= 0.003 && (results[1].1 - 0.259).abs() <= 0.002, "{output}");
}

#[test]
fn search_jxl() {
  let (success, output) = Run::new().output(&test_images().join("jxl"), &["bee"]);
  assert!(success, "{output}");
  let results = results(&output);
  let names: Vec<_> = results.iter().map(|(path, _)| path.trim_start_matches("<test_images_dir>")).collect();
  assert_eq!(names, ["bee.jxl", "bee.jpg"], "{output}");
  // the JPEG XL file was encoded from the JPEG's pixels, so the two should look alike to the model
  assert!((results[0].1 - 0.270).abs() <= 0.003 && (results[1].1 - 0.259).abs() <= 0.002, "{output}");
}

#[test]
fn search_animated_gif() {
  let output = snapshot_test(&images(), &["bee animated", "--top", "15"], "test_search_animated_gif");
  assert!(output.contains("bee_animated.gif"));
}

#[test]
fn search_by_image() {
  let query = images().join("cat.jpg");
  snapshot_test(&images(), &[query.to_str().unwrap()], "test_search_by_image");
}

/// The pixel limit keeps indexing from running out of memory on huge images; an image the user
/// searches by is read regardless.
#[test]
fn searches_by_an_image_larger_than_the_pixel_limit() {
  let run = Run::new();
  assert!(run.output(&images(), &["kitty"]).0);
  let query = images().join("cat.jpg");
  let args = ["--no-indexing", "--max-image-megapixels", "0.0001", query.to_str().unwrap()];
  let (success, output) = run.output(&images(), &args);
  assert!(success, "{output}");
  assert_matches_snapshot(&output, "test_search_by_image");
}

#[test]
fn search_by_image_from_url() {
  snapshot_test(
    &images(),
    &[
      "https://raw.githubusercontent.com/yurijmikhalevich/rclip/5630d6279ee94f0cad823777433d7fbeb921d19e/tests/e2e/images/cat.jpg",
    ],
    "test_search_by_image_from_url",
  );
}

#[test]
fn search_by_non_existing_file() {
  let run = Run::new();
  let output = run.rclip(&images(), &["--json", "./non-existing-file.jpg"]);
  assert!(!output.status.success());
  assert!(output.stdout.is_empty());
  assert!(String::from_utf8_lossy(&output.stderr).contains("non-existing-file.jpg\" not found."));
}

#[test]
fn search_by_not_an_image() {
  let run = Run::new();
  let query = images().join("not-an-image.txt");
  let output = run.rclip(&images(), &["--json", query.to_str().unwrap()]);
  assert!(!output.status.success());
  assert!(output.stdout.is_empty());
  assert!(String::from_utf8_lossy(&output.stderr).contains("not-an-image.txt\" is not an image."));
}

#[test]
fn add_queries() {
  snapshot_test(&images(), &["kitty", "--add", "puppy", "-a", "roof", "+", "fence"], "test_add_queries");
}

#[test]
fn subtract_queries() {
  snapshot_test(&images(), &["kitty", "--subtract", "puppy", "-s", "roof", "-", "fence"], "test_subtract_queries");
}

#[test]
fn add_and_subtract_queries() {
  snapshot_test(&images(), &["kitty", "+", "roof", "-", "fence"], "test_add_and_subtract_queries");
}

#[test]
fn query_multipliers() {
  snapshot_test(&images(), &["kitty", "+", "2:night", "-", "0.5:fence"], "test_query_multipliers");
}

#[test]
fn combine_text_query_with_image_query() {
  let query = images().join("cat.jpg");
  snapshot_test(
    &images(),
    &[query.to_str().unwrap(), "-", "3:cat", "+", "2:bee"],
    "test_combine_text_query_with_image_query",
  );
}

#[test]
fn image_queries_accept_paths_from_the_parent_and_home_folders() {
  let run = Run::new();
  let search_with = |query: &str, home: &str, snap_home: &Path| {
    let output = rclip()
      .args([query, "+", "bee"])
      .current_dir(images())
      .env("RCLIP_DATADIR", &run.datadir)
      .env("HOME", home)
      .env("USERPROFILE", home)
      .env("SNAP_REAL_HOME", snap_home)
      .output()
      .expect("rclip runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).unwrap()
  };
  let search = |query: &str| search_with(query, test_images().to_str().unwrap(), Path::new(""));
  let absolute = search(images().join("cat.jpg").to_str().unwrap());
  assert!(absolute.contains("cat.jpg"), "{absolute}");
  assert_eq!(search("../formats/cat.jpg"), absolute);
  // snapd sets `HOME` and `SNAP_REAL_HOME` itself, so the installed Snap reads `~/` from this user's home
  if std::env::var_os("RCLIP_TEST_RCLIP").is_some_and(|rclip| Path::new(&rclip).starts_with("/snap")) {
    let home = std::env::home_dir().expect("the tests run with a home directory");
    let cat = images().join("cat.jpg");
    let query = format!("~/{}", cat.strip_prefix(home).expect("the checkout is in the home folder").display());
    assert_eq!(search(&query), absolute);
  } else {
    assert_eq!(search("~/formats/cat.jpg"), absolute);
    // In the Snap package, `HOME` is the package's own folder.
    assert_eq!(search_with("~/formats/cat.jpg", "/nonexistent", &test_images()), absolute);
  }
  if cfg!(windows) {
    assert_eq!(search("..\\formats\\cat.jpg"), absolute);
    assert_eq!(search("~\\formats\\cat.jpg"), absolute);
  }
}

#[test]
fn combine_image_query_with_text_query() {
  let query = images().join("cat.jpg");
  snapshot_test(
    &images(),
    &["kitty", "-", query.to_str().unwrap(), "+", "1.5:bee"],
    "test_combine_image_query_with_text_query",
  );
}

#[test]
fn search_empty_dir() {
  let empty = fixtures().join("empty_directory");
  std::fs::create_dir_all(&empty).unwrap();
  snapshot_test(&empty, &["kitty"], "test_search_empty_dir");
}

#[test]
fn search_dir_with_multiple_nested_directories() {
  snapshot_test(&nested(), &["kitty"], "test_search_dir_with_multiple_nested_directories");
}

#[test]
fn search_dir_with_deeply_nested_directories() {
  snapshot_test(&nested(), &["bee"], "test_search_dir_with_deeply_nested_directories");
}

#[test]
fn handles_addition_and_deletion_of_images() {
  let run = Run::new();
  let bee = nested().join("misc").join("bees").join("bee.jpg");
  let copy = bee.with_file_name("bee_copy.jpg");
  struct Cleanup(PathBuf);
  impl Drop for Cleanup {
    fn drop(&mut self) {
      std::fs::remove_file(&self.0).ok();
    }
  }
  // A copy left behind by an interrupted run would be indexed before the test means it to exist.
  std::fs::remove_file(&copy).ok();
  let _cleanup = Cleanup(copy.clone());

  let mut combined = run.output(&nested(), &["bee"]).1;
  std::fs::copy(&bee, &copy).unwrap();
  combined += &run.output(&nested(), &["bee"]).1;
  std::fs::remove_file(&copy).unwrap();
  combined += &run.output(&nested(), &["bee"]).1;
  assert_matches_snapshot(&combined, "test_handles_addition_and_deletion_of_images");
}

#[test]
fn ignores_raw_if_there_is_a_png_named_the_same_way_in_the_same_dir() {
  snapshot_test(&raw(), &["boat on a lake"], "test_ignores_raw_if_there_is_a_png_named_the_same_way_in_the_same_dir");
}

#[test]
fn indexes_raw_if_the_png_named_the_same_way_is_excluded() {
  let (success, output) = Run::new().output(&raw(), &["--exclude", "*.png", "boat on a lake"]);
  assert!(success, "rclip failed:\n{output}");
  assert!(results(&output)[0].0.ends_with("boats on a lake.ARW"), "{output}");
}

#[test]
fn can_read_raw_images() {
  for (query, file, snapshot) in [
    ("green ears of rye", "DSC08882.ARW", "test_can_read_arw_images"),
    ("red half-timbered houses in the snow", "RAW_CANON_EOS_400D.CR2", "test_can_read_cr2_images"),
    ("two parrots on a tree branch", "DSC03671.dng", "test_can_read_dng_images"),
    ("a bowl of tomatoes, potatoes, and a lemon", "RAW_CANON_EOS_R5.CR3", "test_can_read_cr3_images"),
    ("a lake in a mountain valley", "RAW_NIKON_D1X.NEF", "test_can_read_nef_images"),
    ("green leaves", "RAW_OLYMPUS_E-10.ORF", "test_can_read_orf_images"),
    ("a red wooden house with a balcony", "RAW_FUJIFILM_FINEPIX_S5000.RAF", "test_can_read_raf_images"),
    ("yellow autumn bushes", "RAW_PANASONIC_DMC-LX7.RW2", "test_can_read_rw2_images"),
  ] {
    let output = snapshot_test(&raw(), &[query], snapshot);
    assert!(results(&output)[0].0.ends_with(file), "{output}");
  }
}

#[test]
fn unicode_filepaths() {
  snapshot_test(&test_images().join("unicode"), &["鳥"], "test_unicode_filepaths");
}

#[test]
fn filepath_only_prints_paths() {
  let run = Run::new();
  let (success, output) = run.output(&images(), &["kitty", "-f", "-t", "3"]);
  assert!(success);
  assert_eq!(sorted_lines(&output, '\n'), KITTY_TOP_3);
}

/// The best three matches for "kitty", sorted by path. "cat.jpg" and "black cat at night.jpg" score almost the same,
/// so their order may differ between Core ML and ONNX Runtime.
const KITTY_TOP_3: [&str; 3] =
  ["<test_images_dir>black cat at night.jpg", "<test_images_dir>black kitty.jpeg", "<test_images_dir>cat.jpg"];

/// The `terminator`-terminated lines of `output`, sorted; empty if a line is unterminated.
fn sorted_lines(output: &str, terminator: char) -> Vec<&str> {
  if !output.ends_with(terminator) {
    return Vec::new();
  }
  let mut lines: Vec<&str> = output.split_terminator(terminator).collect();
  lines.sort_unstable();
  lines
}

#[test]
fn null_terminates_paths() {
  let run = Run::new();
  let (success, output) = run.output(&images(), &["kitty", "-0", "-t", "3"]);
  assert!(success);
  assert_eq!(sorted_lines(&output, '\0'), KITTY_TOP_3);
}

#[test]
fn json_output_matches_the_table() {
  let run = Run::new();
  let table = run.rclip(&images(), &["kitty"]);
  let json = run.rclip(&images(), &["kitty", "--json", "--no-indexing"]);
  assert!(table.status.success() && json.status.success());
  let table = String::from_utf8(table.stdout).unwrap();
  let expected: Vec<serde_json::Value> = results(&table)
    .into_iter()
    .map(|(filepath, score)| serde_json::json!({ "score": score, "filepath": filepath }))
    .collect();
  assert_eq!(serde_json::from_slice::<serde_json::Value>(&json.stdout).unwrap(), serde_json::Value::Array(expected));
}

#[test]
fn no_indexing_searches_the_existing_index_only() {
  let run = Run::new();
  let (success, output) = run.output(&images(), &["kitty", "--no-indexing"]);
  assert!(success);
  assert_eq!(output, "score\tfilepath\n");
}

#[test]
fn index_only_indexes_without_searching() {
  let run = Run::new();
  let output = run.rclip(&images(), &["--index-only"]);
  let stderr = String::from_utf8_lossy(&output.stderr);
  assert!(output.status.success(), "{stderr}");
  assert!(output.stdout.is_empty());
  assert!(!stderr.contains("--no-indexing"), "{stderr}");
  let (success, output) = run.output(&images(), &["kitty", "--no-indexing"]);
  assert!(success, "{output}");
  assert!(!results(&output).is_empty(), "{output}");
}

/// CI runs it on Mesa's lavapipe on Linux and on WARP on Windows, which emulate a GPU on the CPU.
#[cfg(feature = "webgpu")]
#[test]
#[ignore = "needs a GPU"]
fn gpu_indexes_like_the_cpu() {
  let run = Run::new();
  let (success, output) = run.output(&images(), &["--index-only", "--gpu"]);
  assert!(success, "{output}");
  let (success, output) = run.output(&images(), &["kitty", "--no-indexing"]);
  assert!(success, "{output}");
  assert_matches_snapshot(&output, "test_search");
}

#[test]
fn interactive_rejects_unsupported_terminal_in_non_tty() {
  let run = Run::new();
  let output = run.rclip(&fixtures().join("empty_directory"), &["--interactive"]);
  assert_eq!(output.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&output.stderr).contains("rclip:"));
}

#[test]
fn rejects_conflicting_arguments() {
  let run = Run::new();
  for args in
    [&["--force-interactive", "--force-preview"][..], &["--interactive", "cat"], &[], &["--index-only", "cat"]]
  {
    let output = run.rclip(&images(), args);
    assert_eq!(output.status.code(), Some(2), "{args:?}");
  }
}

#[test]
fn prints_the_version() {
  let run = Run::new();
  let output = run.rclip(&images(), &["--version"]);
  assert_eq!(String::from_utf8(output.stdout).unwrap(), format!("rclip {}\n", env!("CARGO_PKG_VERSION")));
}

const VISUAL: &str = "ViT-B-32-256-datacomp_s34b_b86k/visual.onnx";
const TEXTUAL: &str = "ViT-B-32-256-datacomp_s34b_b86k/textual.onnx";
const WEIGHTS: [&str; 3] = [VISUAL, TEXTUAL, "tokenizer/bpe_simple_vocab_16e6.txt.gz"];
const NOTICES: [&str; 4] = ["LICENSE", "OPENAI-CLIP-MIT.txt", "README.md", "THIRD_PARTY_NOTICES.md"];
/// Only macOS uses the Core ML package: it indexes with it once the package is compiled.
const CORE_ML_PACKAGE: [&str; 2] = [
  "ViT-B-32-256-datacomp_s34b_b86k/visual.mlpackage/Manifest.json",
  "ViT-B-32-256-datacomp_s34b_b86k/visual.mlpackage/Data/weights.bin",
];
const COMPILED_CORE_ML_MODEL: &str = "ViT-B-32-256-datacomp_s34b_b86k/visual.mlmodelc";

/// A temporary directory inside the data directory, which a confined rclip can reach, unlike `/tmp`.
fn tempdir() -> tempfile::TempDir {
  tempfile::tempdir_in(datadir()).unwrap()
}

/// The model repository commit that rclip downloads from.
const MODEL_REVISION: &str = "17b9d07433aad73f70d338d8a1c7a4cef83887e0";

/// A stand-in for the Hugging Face Hub that has rclip's model and a file that rclip never needs.
/// Every file it serves contains its own path, so the model files fail their SHA-256 check. The notices are listed
/// first, so they download before rclip stops at the first model file.
struct FakeHub {
  endpoint: String,
  downloads: Arc<Mutex<Vec<String>>>,
  /// The `Authorization` header of every request, or an empty string for a request without one.
  authorizations: Arc<Mutex<Vec<String>>>,
}

impl FakeHub {
  fn start() -> Self {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let downloads = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&downloads);
    let authorizations = Arc::new(Mutex::new(Vec::new()));
    let authorization_log = Arc::clone(&authorizations);
    let siblings: Vec<_> = [&NOTICES[..], &WEIGHTS, &CORE_ML_PACKAGE, &["another-model/visual.onnx"]]
      .concat()
      .iter()
      .map(|file| serde_json::json!({ "rfilename": file, "size": file.len() }))
      .collect();
    let listing = serde_json::json!({ "siblings": siblings }).to_string();
    std::thread::spawn(move || {
      for stream in listener.incoming() {
        let mut stream = stream.unwrap();
        let mut lines = BufReader::new(&stream).lines().map_while(Result::ok);
        let Some(request) = lines.next() else { continue };
        // Read all the headers: closing a connection with unread data can reset it.
        let headers: Vec<String> = lines.take_while(|line| !line.is_empty()).collect();
        let authorization = headers.iter().find_map(|header| {
          let (name, value) = header.split_once(": ")?;
          name.eq_ignore_ascii_case("authorization").then(|| value.to_string())
        });
        authorization_log.lock().unwrap().push(authorization.unwrap_or_default());
        let path = request.split(' ').nth(1).unwrap_or_default();
        let listing_path = format!("/api/models/yurijmikhalevich/rclip-models/revision/{MODEL_REVISION}?blobs=true");
        let file = path.strip_prefix(&format!("/yurijmikhalevich/rclip-models/resolve/{MODEL_REVISION}/"));
        let (status, body) = match file {
          Some(file) => {
            log.lock().unwrap().push(file.to_string());
            ("200 OK", file)
          }
          None if path == listing_path => ("200 OK", listing.as_str()),
          None => ("404 Not Found", ""),
        };
        write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).ok();
      }
    });
    FakeHub { endpoint, downloads, authorizations }
  }

  /// Runs rclip with `datadir` as its data directory. The run fails after the download because the
  /// downloaded files are not real models.
  fn rclip(&self, datadir: &Path) {
    let mut command = rclip();
    command
      .arg("kitty")
      .current_dir(fixtures().join("empty_directory"))
      .env("HF_ENDPOINT", &self.endpoint)
      .env("RCLIP_DATADIR", datadir)
      .env("HF_TOKEN", "token")
      .env_remove("RCLIP_USE_ONNX_ON_MACOS");
    command.output().expect("rclip runs");
  }

  fn downloads(&self) -> Vec<String> {
    let mut downloads = self.downloads.lock().unwrap().clone();
    downloads.sort();
    downloads
  }
}

fn assert_downloaded(datadir: &Path, files: &[&str]) {
  for file in files {
    assert_eq!(std::fs::read_to_string(datadir.join(file)).ok().as_deref(), Some(*file));
  }
}

#[test]
fn rejects_a_model_file_that_fails_its_sha256_check() {
  let hub = FakeHub::start();
  let datadir = tempdir();
  hub.rclip(datadir.path());
  let mut downloads = [&NOTICES[..], &[VISUAL]].concat();
  downloads.sort();
  assert_eq!(hub.downloads(), downloads);
  assert_downloaded(datadir.path(), &NOTICES);
  assert!(!datadir.path().join(VISUAL).exists());
  // HF_TOKEN authenticates the requests, which raises Hugging Face's rate limits
  assert!(hub.authorizations.lock().unwrap().iter().all(|authorization| authorization == "Bearer token"));
}

#[test]
fn downloads_only_the_notices_for_an_already_downloaded_model() {
  let hub = FakeHub::start();
  let datadir = tempdir();
  for file in WEIGHTS.iter().chain(&CORE_ML_PACKAGE) {
    let path = datadir.path().join(file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, "").unwrap();
  }
  std::fs::create_dir(datadir.path().join(COMPILED_CORE_ML_MODEL)).unwrap();
  hub.rclip(datadir.path());
  assert_eq!(hub.downloads(), NOTICES);
  assert_downloaded(datadir.path(), &NOTICES);
}

#[cfg(target_os = "macos")]
#[test]
fn compiles_a_downloaded_core_ml_package_that_is_not_compiled_yet() {
  let run = Run::new();
  let core_ml_rclip = || {
    let mut command = rclip();
    command.arg("kitty").current_dir(fixtures().join("empty_directory")).env("RCLIP_DATADIR", &run.datadir);
    command.env_remove("RCLIP_USE_ONNX_ON_MACOS").status().expect("rclip runs").success()
  };
  // The first run downloads the model.
  assert!(core_ml_rclip());
  let compiled = run.datadir.join(COMPILED_CORE_ML_MODEL);
  std::fs::remove_dir_all(&compiled).unwrap();
  assert!(core_ml_rclip());
  assert!(compiled.is_dir());
}

#[test]
fn loads_only_the_encoder_that_the_query_needs() {
  let run = Run::new();
  let empty = fixtures().join("empty_directory");
  // The first run downloads the model.
  assert!(run.rclip(&empty, &["kitty"]).status.success());
  let image = images().join("cat.jpg");
  for (unused, query) in [(VISUAL, "kitty"), (TEXTUAL, image.to_str().unwrap())] {
    let datadir = tempdir();
    for file in WEIGHTS.iter().chain(&NOTICES) {
      let path = datadir.path().join(file);
      std::fs::create_dir_all(path.parent().unwrap()).unwrap();
      if *file == unused {
        std::fs::write(path, "not a model").unwrap();
      } else {
        std::fs::hard_link(run.datadir.join(file), path).unwrap();
      }
    }
    // Without Core ML, this data directory is complete on macOS too.
    let output = rclip()
      .args(["--no-indexing", query])
      .current_dir(&empty)
      .env("RCLIP_DATADIR", datadir.path())
      .env("RCLIP_USE_ONNX_ON_MACOS", "1")
      .output()
      .expect("rclip runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  }
}

#[cfg(unix)]
#[test]
fn interactive_starts_and_exits_cleanly() {
  use std::io::{Read, Write};
  use std::os::fd::{FromRawFd, OwnedFd};
  use std::os::unix::process::CommandExt;
  use std::time::{Duration, Instant};

  let run = Run::new();
  // The first run downloads the model, which can take longer than the UI below is given to start.
  let (success, output) = run.output(&fixtures().join("empty_directory"), &["cat"]);
  assert!(success, "{output}");
  let (mut controller, device) = unsafe {
    let (mut controller, mut device) = (0, 0);
    let mut size = libc::winsize { ws_row: 40, ws_col: 120, ws_xpixel: 1200, ws_ypixel: 800 };
    assert_eq!(
      libc::openpty(&mut controller, &mut device, std::ptr::null_mut(), std::ptr::null_mut(), &raw mut size),
      0
    );
    (std::fs::File::from_raw_fd(controller), OwnedFd::from_raw_fd(device))
  };
  let mut command = rclip();
  command
    .arg("--force-interactive")
    .current_dir(fixtures().join("empty_directory"))
    .env("RCLIP_DATADIR", &run.datadir)
    .stdin(device.try_clone().unwrap())
    .stdout(device.try_clone().unwrap())
    .stderr(device);
  // SAFETY: setsid and ioctl are async-signal-safe; they make the pseudo-terminal the controlling
  // terminal of the child, like a real terminal session.
  unsafe {
    command.pre_exec(|| {
      libc::setsid();
      libc::ioctl(0, libc::TIOCSCTTY as _, 0);
      Ok(())
    });
  }
  let mut child = command.spawn().unwrap();

  // Read the output on another thread until the UI has drawn its hotkeys.
  let mut reader = controller.try_clone().unwrap();
  let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
  let collected = std::sync::Arc::clone(&output);
  std::thread::spawn(move || {
    let mut buffer = [0u8; 4096];
    while let Ok(read) = reader.read(&mut buffer) {
      if read == 0 {
        break;
      }
      collected.lock().unwrap().extend_from_slice(&buffer[..read]);
    }
  });
  let started = Instant::now();
  while !String::from_utf8_lossy(&output.lock().unwrap()).contains("Quit") {
    assert!(started.elapsed() < Duration::from_secs(60), "the interactive UI did not start");
    std::thread::sleep(Duration::from_millis(50));
  }
  controller.write_all(b"\x03").unwrap();
  let status = loop {
    if let Some(status) = child.try_wait().unwrap() {
      break status;
    }
    assert!(started.elapsed() < Duration::from_secs(60), "the interactive UI did not exit");
    std::thread::sleep(Duration::from_millis(50));
  };
  assert!(status.success(), "{status}");
}
