use std::ffi::OsString;

use clap::error::ErrorKind;
use clap::{ArgAction, CommandFactory, Parser};

const HINTS: &str = "\
hints:
  - relative file path should be prefixed with ./ or ../, e.g. \"./cat.jpg\", not \"cat.jpg\"; ~/ is the home folder; on Windows, .\\, ..\\ and ~\\ work too
  - any query can be prefixed with a multiplier, e.g. \"2:cat\", \"0.5:./cat-sleeps-on-a-chair.jpg\"; adding a \
multiplier is especially useful when combining image and text queries because image queries are usually weighted \
more than text ones
  - higher scores mean better matches; compare scores only within the results of one query

get help:
  https://github.com/yurijmikhalevich/rclip/discussions/new/choose";

/// The pixel cap from `--max-image-megapixels`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaxImagePixels {
  /// Chosen from the available memory.
  Auto,
  Disabled,
  Limit(u64),
}

#[derive(Debug, Parser)]
#[command(
  name = "rclip",
  version,
  about = "rclip is a semantic photo search tool for the command line;\n\
           it searches images in the current directory and its subdirectories",
  after_help = HINTS,
  disable_version_flag = true,
  max_term_width = 100
)]
pub struct Args {
  /// a text query or a path/URL to an image file; cannot be used with --interactive or --index-only
  pub query: Option<String>,

  #[arg(long, short = 'v', action = ArgAction::Version, help = concat!("prints \"rclip ", env!("CARGO_PKG_VERSION"), "\""))]
  pub version: (),

  /// a text query or a path/URL to an image file to add to the "original" query, can be used multiple times;
  /// "+ QUERY" is a shorthand
  #[arg(long, short = 'a', value_name = "QUERY", allow_hyphen_values = true)]
  pub add: Vec<String>,

  /// a text query or a path/URL to an image file to subtract from the "original" query, can be used multiple
  /// times; "- QUERY" is a shorthand
  #[arg(long, short = 's', visible_alias = "sub", value_name = "QUERY", allow_hyphen_values = true)]
  pub subtract: Vec<String>,

  /// number of top results to display, or load per search batch with --interactive; default: 10, or 100 with
  /// --interactive; interactive maximum: 100
  #[arg(long, short = 't', value_parser = positive_int)]
  pub top: Option<usize>,

  /// opens the interactive terminal UI; enter queries in the UI
  #[arg(long, short = 'i', group = "display_mode")]
  pub interactive: bool,

  /// preview results in the terminal using Kitty graphics (e.g. Kitty, Ghostty, latest iTerm2, Konsole)
  #[arg(long, short = 'p', group = "display_mode")]
  pub preview: bool,

  /// outputs only filepaths
  #[arg(long, short = 'f', group = "display_mode")]
  pub filepath_only: bool,

  /// outputs only filepaths, each terminated by a NUL character instead of a newline (for xargs -0)
  #[arg(long, short = '0', group = "display_mode")]
  pub null: bool,

  /// outputs results as a JSON array of {"score": ..., "filepath": ...} objects, ordered from the best match;
  /// progress and warnings go to stderr
  #[arg(long, group = "display_mode")]
  pub json: bool,

  /// forces interactive mode even if the terminal is not recognized as supporting Kitty graphics
  #[arg(long)]
  pub force_interactive: bool,

  /// forces image previews even if the terminal is not recognized as supporting Kitty graphics
  #[arg(long)]
  pub force_preview: bool,

  /// preview height in pixels; default: 400
  #[arg(
    long,
    short = 'H',
    value_name = "PREVIEW_HEIGHT_PX",
    value_parser = clap::value_parser!(u32).range(1..),
    default_value_t = 400,
    hide_default_value = true
  )]
  pub preview_height: u32,

  /// allows to skip updating the index if no images were added, changed, or removed
  #[arg(long, short = 'n', visible_aliases = ["skip-index", "skip-indexing"])]
  pub no_indexing: bool,

  /// only updates the index, without searching, e.g. to index new images on a schedule so later searches start
  /// right away
  #[arg(
    long,
    conflicts_with_all = [
      "query", "add", "subtract", "top", "display_mode", "force_interactive", "force_preview", "preview_height",
      "no_indexing",
    ]
  )]
  pub index_only: bool,

  /// the size of the image batch used when updating the search index; larger values may improve the indexing
  /// speed a bit on some hardware but will increase RAM usage; default: 8
  #[arg(long, short = 'b', value_parser = positive_int, default_value_t = 8, hide_default_value = true)]
  pub indexing_batch_size: usize,

  /// indexes new images on the GPU, through Direct3D 12 on Windows and Vulkan on Linux; several times faster with a
  /// dedicated graphics card, but can be slower than the CPU with an integrated one; searches still run on the CPU
  #[cfg(feature = "webgpu")]
  #[arg(long, conflicts_with = "no_indexing")]
  pub gpu: bool,

  /// a gitignore pattern of files and directories to skip, e.g. "*.png" or "Archive/" (matched from the current
  /// directory, with "/" between folders, ignoring case); can be used multiple times; a pattern starting with "!"
  /// indexes what rclip skips by default: hidden files and directories, @eaDir, node_modules, bower_components,
  /// site-packages, dist-packages, __pycache__, System Volume Information, $RECYCLE.BIN, #recycle, #snapshot,
  /// @Recycle, @Recently-Snapshot, Lightroom's *.lrdata and *.lrlibrary, macOS Photos' *.photoslibrary, and
  /// Nextcloud's appdata_*
  #[arg(long, value_name = "PATTERN")]
  pub exclude: Vec<String>,

  /// maximum size, in megapixels, an image may have to be indexed; larger images are skipped to avoid running out
  /// of memory on huge or maliciously crafted images; pass "none" to disable the limit; default: chosen
  /// automatically based on available memory
  #[arg(long, value_name = "MP", value_parser = max_image_megapixels, default_value = "auto", hide_default_value = true)]
  pub max_image_megapixels: MaxImagePixels,
}

fn positive_int(value: &str) -> Result<usize, String> {
  match value.parse::<i64>() {
    Ok(number) if number >= 1 => Ok(number as usize),
    Ok(_) => Err("should be >0".into()),
    Err(_) => Err(format!("invalid int value: '{value}'")),
  }
}

fn max_image_megapixels(value: &str) -> Result<MaxImagePixels, String> {
  let lower = value.to_ascii_lowercase();
  if lower == "auto" {
    return Ok(MaxImagePixels::Auto);
  }
  if ["none", "off", "disable", "disabled", "0"].contains(&lower.as_str()) {
    return Ok(MaxImagePixels::Disabled);
  }
  let megapixels = value
    .trim()
    .parse::<f64>()
    .ok()
    .filter(|megapixels| megapixels.is_finite())
    .ok_or("should be a number, \"auto\", or \"none\" to disable the limit")?;
  if megapixels <= 0.0 {
    return Err("should be >0, \"auto\", or \"none\" to disable the limit".into());
  }
  Ok(MaxImagePixels::Limit((megapixels * 1_000_000.0).round_ties_even() as u64))
}

/// Validated arguments with the derived result count.
#[derive(Debug)]
pub struct Options {
  pub args: Args,
  pub top_k: usize,
}

/// Clap cannot declare `+` and `-` options, so `rclip cat + dog - fence` is translated before parsing.
fn translate_sign_options(args: impl IntoIterator<Item = OsString>) -> Vec<OsString> {
  let mut translated = Vec::new();
  let mut options_ended = false;
  for (index, arg) in args.into_iter().enumerate() {
    if index > 0 && !options_ended {
      if arg == "--" {
        options_ended = true;
      } else if arg == "+" {
        translated.push("--add".into());
        continue;
      } else if arg == "-" {
        translated.push("--subtract".into());
        continue;
      } else if let Some(value) = arg.to_str().and_then(|arg| arg.strip_prefix("+=")) {
        translated.push(format!("--add={value}").into());
        continue;
      } else if let Some(value) = arg.to_str().and_then(|arg| arg.strip_prefix("-=")) {
        translated.push(format!("--subtract={value}").into());
        continue;
      }
    }
    translated.push(arg);
  }
  translated
}

pub fn parse() -> Options {
  parse_from(std::env::args_os())
}

pub fn parse_from(args: impl IntoIterator<Item = OsString>) -> Options {
  let mut args = Args::parse_from(translate_sign_options(args));
  let error = |message: &str| -> ! { Args::command().error(ErrorKind::ArgumentConflict, message).exit() };

  if args.force_interactive && args.preview && !args.force_preview {
    error("--force-interactive cannot be used with --preview");
  }
  if args.force_preview && args.interactive && !args.force_interactive {
    error("--force-preview cannot be used with --interactive");
  }
  if args.force_interactive && args.force_preview {
    error("--force-interactive and --force-preview cannot be used together");
  }
  let paths_or_json = args.filepath_only || args.null || args.json;
  if args.force_interactive && paths_or_json {
    error("--force-interactive cannot be used with --filepath-only, --null, or --json");
  }
  if args.force_preview && paths_or_json {
    error("--force-preview cannot be used with --filepath-only, --null, or --json");
  }
  args.interactive |= args.force_interactive;
  args.preview |= args.force_preview;

  if args.query.is_none() && !args.interactive && !args.index_only {
    error("query is required unless --interactive or --index-only is used");
  }
  if args.interactive && args.query.is_some() {
    error("--interactive does not accept a query");
  }
  if args.interactive && (!args.add.is_empty() || !args.subtract.is_empty()) {
    error("--interactive does not support --add or --subtract");
  }
  if args.interactive && args.top.is_some_and(|top| top > 100) {
    error("--top cannot exceed 100 with --interactive");
  }
  let top_k = args.top.unwrap_or(if args.interactive { 100 } else { 10 });
  Options { args, top_k }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn args(line: &[&str]) -> Args {
    Args::try_parse_from(translate_sign_options(
      std::iter::once("rclip").chain(line.iter().copied()).map(OsString::from),
    ))
    .unwrap()
  }

  #[test]
  fn verifies_the_command() {
    Args::command().debug_assert();
  }

  #[test]
  fn parses_sign_options_like_argparse() {
    let parsed = args(&["kitty", "+", "roof", "-", "fence", "--add", "puppy", "-a", "x", "--sub", "y", "-s", "z"]);
    assert_eq!(parsed.query.as_deref(), Some("kitty"));
    assert_eq!(parsed.add, ["roof", "puppy", "x"]);
    assert_eq!(parsed.subtract, ["fence", "y", "z"]);
    let parsed = args(&["kitty", "+=roof", "-=fence", "+=-x"]);
    assert_eq!(parsed.add, ["roof", "-x"]);
    assert_eq!(parsed.subtract, ["fence"]);
  }

  #[test]
  fn parses_defaults() {
    let parsed = args(&["cat"]);
    assert_eq!(parsed.indexing_batch_size, 8);
    assert_eq!(parsed.preview_height, 400);
    assert_eq!(parsed.max_image_megapixels, MaxImagePixels::Auto);
    assert!(parsed.exclude.is_empty());
    assert!(!parsed.no_indexing);
  }

  #[test]
  fn parses_aliases() {
    let parsed = args(&["cat", "--skip-index", "-t", "5", "--exclude", "a/", "--exclude", "!.*"]);
    assert!(parsed.no_indexing);
    assert_eq!(parsed.top, Some(5));
    assert_eq!(parsed.exclude, ["a/", "!.*"]);
    assert!(args(&["cat", "--skip-indexing"]).no_indexing);
    assert!(args(&["cat", "-n"]).no_indexing);
  }

  #[test]
  fn parses_max_image_megapixels() {
    assert_eq!(max_image_megapixels("AUTO"), Ok(MaxImagePixels::Auto));
    for disabled in ["none", "off", "disable", "disabled", "0"] {
      assert_eq!(max_image_megapixels(disabled), Ok(MaxImagePixels::Disabled));
    }
    assert_eq!(max_image_megapixels("12.5"), Ok(MaxImagePixels::Limit(12_500_000)));
    assert!(max_image_megapixels("-1").is_err());
    assert!(max_image_megapixels("lots").is_err());
    for not_finite in ["1e309", "inf", "NaN"] {
      assert!(max_image_megapixels(not_finite).is_err(), "{not_finite}");
    }
  }

  #[test]
  fn rejects_non_positive_numbers() {
    assert!(positive_int("0").is_err());
    assert_eq!(positive_int("3"), Ok(3));
    assert!(Args::try_parse_from(["rclip", "cat", "--preview-height", "0"]).is_err());
    assert_eq!(args(&["cat", "-H", "1"]).preview_height, 1);
  }

  #[test]
  fn display_modes_are_mutually_exclusive() {
    for line in
      [["cat", "-i", "-p"], ["cat", "-p", "-f"], ["cat", "-i", "-f"], ["cat", "-f", "-0"], ["cat", "-0", "--json"]]
    {
      let full = std::iter::once("rclip").chain(line).map(OsString::from);
      assert!(Args::try_parse_from(full).is_err());
    }
  }

  #[test]
  fn index_only_rejects_search_arguments() {
    assert!(args(&["--index-only", "-b", "4", "--exclude", "a/", "--max-image-megapixels", "none"]).index_only);
    let conflicting: [&[&str]; 11] = [
      &["cat"],
      &["-a", "cat"],
      &["-s", "cat"],
      &["-t", "5"],
      &["-i"],
      &["-f"],
      &["--json"],
      &["-H", "9"],
      &["--force-interactive"],
      &["--force-preview"],
      &["-n"],
    ];
    for line in conflicting {
      let full = ["rclip", "--index-only"].into_iter().chain(line.iter().copied()).map(OsString::from);
      assert!(Args::try_parse_from(translate_sign_options(full)).is_err(), "{line:?}");
    }
  }

  #[test]
  fn derives_top_k() {
    let options = parse_from(["rclip", "cat"].map(OsString::from));
    assert_eq!(options.top_k, 10);
    let options = parse_from(["rclip", "--force-interactive"].map(OsString::from));
    assert!(options.args.interactive);
    assert_eq!(options.top_k, 100);
  }
}
