//! Accuracy benchmarks for the model and the search pipeline.
//!
//! Usage: `cargo run --release --example benchmark -- <cifar100|imagenet|similarity-search|wide-photos>...`
//!
//! `benchmarks/README.md` explains how to get the datasets and lists the expected results.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rclip::db::{Db, VectorCacheReset};
use rclip::imaging::{self, RgbImage, preprocess};
use rclip::index::{self, IndexOptions};
use rclip::model::download::ModelFiles;
use rclip::model::{Model, TextQueries, VECTOR_SIZE};
use rclip::search::{Query, Search};
use rclip::vector;
use rclip::walk::PathFilter;

#[derive(clap::Parser)]
struct Args {
  #[arg(required = true)]
  benchmarks: Vec<Benchmark>,
}

#[derive(clap::ValueEnum, Clone, Copy, PartialEq)]
enum Benchmark {
  Cifar100,
  Imagenet,
  SimilaritySearch,
  WidePhotos,
}

fn main() -> Result<()> {
  let Args { benchmarks } = clap::Parser::parse();
  let datasets =
    std::env::var_os("BENCHMARK_DATASET_DIR").map_or_else(|| PathBuf::from("benchmarks/datasets"), PathBuf::from);
  let batch_size = match std::env::var("BENCHMARK_BATCH_SIZE") {
    Ok(value) => value.parse::<NonZeroUsize>().context("BENCHMARK_BATCH_SIZE must be a positive number")?.get(),
    Err(_) => 256,
  };
  let files = ModelFiles::new(&rclip::paths::datadir()?);
  files.ensure_downloaded()?;
  let model = Model::new(files, TextQueries::Many);
  // indexing ImageNet takes hours, so the benchmarks that need it share one index
  let mut imagenet_index = None;
  for benchmark in benchmarks {
    match benchmark {
      Benchmark::Cifar100 => cifar100(&model, &datasets, batch_size)?,
      Benchmark::WidePhotos => wide_photos(&model, &datasets, batch_size)?,
      Benchmark::Imagenet | Benchmark::SimilaritySearch => {
        if imagenet_index.is_none() {
          imagenet_index = Some(ImageNet::index(&model, &datasets, batch_size)?);
        }
        let index = imagenet_index.as_ref().expect("the images were just indexed");
        if benchmark == Benchmark::Imagenet {
          imagenet(&model, index, batch_size)?
        } else {
          similarity_search(&model, index)?
        }
      }
    }
  }
  Ok(())
}

/// Zero-shot classification of the CIFAR-100 test images by their class names.
fn cifar100(model: &Model, datasets: &Path, batch_size: usize) -> Result<()> {
  // a record is a coarse label, a fine label, and the red, green, and blue planes of a 32x32 image
  const PLANE: usize = 32 * 32;
  const RECORD: usize = 2 + 3 * PLANE;
  let dataset = datasets.join("cifar-100-binary");
  let names = std::fs::read_to_string(dataset.join("fine_label_names.txt")).context("cannot read the class names")?;
  let classes = text_features(model, &names.lines().collect::<Vec<_>>(), batch_size)?;
  let records = std::fs::read(dataset.join("test.bin")).context("cannot read the test images")?;
  let mut accuracy = Accuracy::default();
  for batch in records.chunks(RECORD * batch_size) {
    let mut tensors = Vec::new();
    for record in batch.as_chunks::<RECORD>().0 {
      let planes = &record[2..];
      let pixels = (0..PLANE).flat_map(|pixel| [planes[pixel], planes[PLANE + pixel], planes[2 * PLANE + pixel]]);
      preprocess::preprocess_into(&RgbImage { width: 32, height: 32, pixels: pixels.collect() }, &mut tensors);
    }
    let features = model.image_features(tensors)?;
    for (record, image) in batch.as_chunks::<RECORD>().0.iter().zip(features.as_chunks::<VECTOR_SIZE>().0) {
      let scores = classes.as_chunks::<VECTOR_SIZE>().0.iter().map(|class| f64::from(dot(class, image)));
      accuracy.add(&best_classes(scores), usize::from(record[1]));
    }
  }
  accuracy.print();
  Ok(())
}

/// Zero-shot classification of the indexed ImageNet-1k training images by their class descriptions.
fn imagenet(model: &Model, imagenet: &ImageNet, batch_size: usize) -> Result<()> {
  let classes = &imagenet.classes;
  let descriptions: Vec<String> = classes.iter().map(|(_, description)| format!("photo of {description}")).collect();
  let features = text_features(model, &descriptions.iter().map(String::as_str).collect::<Vec<_>>(), batch_size)?;
  // scored like a search scores the stored vectors
  let queries: Vec<vector::Query> =
    features.as_chunks::<VECTOR_SIZE>().0.iter().map(|class| vector::Query::new(&class.map(f64::from))).collect();
  let accuracies =
    imagenet.index.db.scan_vectors(&imagenet.index.directory, Accuracy::default, |accuracy, filepath, vector| {
      let target = classes.iter().position(|(id, _)| id == image_class(filepath));
      let scores = queries.iter().map(|query| query.score(vector));
      accuracy.add(&best_classes(scores), target.context("the image belongs to an unknown class")?);
      Ok(())
    })?;
  let mut total = Accuracy::default();
  for accuracy in accuracies {
    total.processed += accuracy.processed;
    total.top1 += accuracy.top1;
    total.top5 += accuracy.top5;
  }
  total.print();
  Ok(())
}

/// Searches by ten images of every ImageNet-1k class and measures how many of the 100 best matches
/// belong to the class of the query image.
fn similarity_search(model: &Model, imagenet: &ImageNet) -> Result<()> {
  const QUERIES_PER_CLASS: usize = 10;
  let filter = PathFilter::new(&[])?;
  let search = Search { db: &imagenet.index.db, model, filter: &filter, directory: &imagenet.index.directory };
  // sorted, so every run queries the same images
  let mut filepaths = imagenet.index.db.filepaths(&imagenet.index.directory)?;
  filepaths.sort();
  let (mut queries, mut accuracy) = (0, 0.0);
  for (class, _) in &imagenet.classes {
    for filepath in filepaths.iter().filter(|filepath| image_class(filepath) == class).take(QUERIES_PER_CLASS) {
      let results = search.search(&Query { query: filepath, add: &[], subtract: &[] }, 100, None)?;
      let matches = results.iter().filter(|result| image_class(&result.filepath) == class).count();
      accuracy += matches as f64 / results.len() as f64;
      queries += 1;
    }
  }
  println!("Queries: {queries}");
  println!("Accuracy: {}", accuracy / f64::from(queries));
  Ok(())
}

/// Searches the Open Images validation photos by the hand-written queries in `wide-photos.tsv` and reports how
/// often each query finds its photo among the best 1, 5, and 10 matches. Every photo is at least 4:3 or 3:4; `edge`
/// queries describe things near its edges, which a square crop of the center would cut off, and `center` queries
/// describe things in its center.
fn wide_photos(model: &Model, datasets: &Path, batch_size: usize) -> Result<()> {
  let index = TemporaryIndex::new(model, &datasets.join("open_images").join("validation"), batch_size)?;
  let queries = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks").join("wide-photos.tsv");
  let queries = std::fs::read_to_string(queries).context("cannot read the queries")?;
  let filter = PathFilter::new(&[])?;
  let search = Search { db: &index.db, model, filter: &filter, directory: &index.directory };
  for region in ["edge", "center"] {
    let (mut queried, mut found) = (0, [0; 3]);
    for line in queries.lines().filter(|line| !line.is_empty() && !line.starts_with('#')) {
      let [query, image, line_region] = line.split('\t').collect::<Vec<_>>()[..] else {
        anyhow::bail!("a query line is not a query, an image ID, and a region: {line}");
      };
      if line_region != region {
        continue;
      }
      let filepath = format!("{}{}{image}.jpg", index.directory, std::path::MAIN_SEPARATOR);
      index
        .db
        .image_state(&filepath)?
        .with_context(|| format!("{filepath} is not indexed; see benchmarks/README.md"))?;
      let results = search.search(&Query { query, add: &[], subtract: &[] }, 10, None)?;
      let rank = results.iter().position(|result| result.filepath == filepath);
      queried += 1;
      for (found, k) in found.iter_mut().zip([1, 5, 10]) {
        *found += u32::from(rank.is_some_and(|rank| rank < k));
      }
    }
    println!("{region} queries: {queried}");
    for (found, k) in found.iter().zip([1, 5, 10]) {
      println!("{region} recall@{k}: {:.4}", f64::from(*found) / f64::from(queried));
    }
  }
  Ok(())
}

/// An index of a directory in a temporary data directory, deleted when the benchmark ends.
struct TemporaryIndex {
  db: Db,
  /// Fields drop in order, so the index closes before its directory is deleted.
  _datadir: tempfile::TempDir,
  /// The absolute path of the indexed directory.
  directory: String,
}

impl TemporaryIndex {
  fn new(model: &Model, directory: &Path, batch_size: usize) -> Result<Self> {
    let directory =
      std::path::absolute(directory)?.into_os_string().into_string().ok().context("the dataset path is not UTF-8")?;
    let datadir = tempfile::tempdir()?;
    let db = Db::open(&datadir.path().join("db.sqlite3"), VectorCacheReset::Allow)?;
    let workers = index::loading_workers();
    let options = IndexOptions {
      batch_size,
      max_pixels: Some(imaging::default_max_image_pixels(workers)),
      workers,
      stop_on_encoder_error: false,
    };
    let encoder = || -> Result<index::Encoder> {
      let encoder = model.index_encoder(
        #[cfg(feature = "webgpu")]
        false,
      )?;
      Ok(Box::new(move |batch| encoder.encode(batch)))
    };
    index::ensure_index(&db, encoder, &PathFilter::new(&[])?, &directory, &options)?;
    Ok(TemporaryIndex { db, _datadir: datadir, directory })
  }
}

struct ImageNet {
  index: TemporaryIndex,
  /// The class IDs with their descriptions.
  classes: Vec<(String, String)>,
}

impl ImageNet {
  /// Indexes the training images into a temporary index.
  fn index(model: &Model, datasets: &Path, batch_size: usize) -> Result<Self> {
    let dataset = datasets.join("imagenet_1k");
    let source = std::fs::read_to_string(dataset.join("classes.py")).context("cannot read the classes")?;
    let entry = regex::Regex::new(r#"(?m)^\s*"(n\d+)": "(.*)",?$"#).expect("the pattern is valid");
    let classes: Vec<(String, String)> =
      entry.captures_iter(&source).map(|class| (class[1].to_string(), class[2].to_string())).collect();
    Ok(ImageNet { index: TemporaryIndex::new(model, &dataset.join("data"), batch_size)?, classes })
  }
}

/// ImageNet files are named `<class ID>_<image ID>.JPEG`.
fn image_class(filepath: &str) -> &str {
  let name = filepath.rsplit(std::path::MAIN_SEPARATOR).next().unwrap_or(filepath);
  name.split('_').next().unwrap_or(name)
}

fn text_features(model: &Model, texts: &[&str], batch_size: usize) -> Result<Vec<f32>> {
  let mut features = Vec::with_capacity(texts.len() * VECTOR_SIZE);
  for batch in texts.chunks(batch_size) {
    features.extend(model.text_features(batch)?);
  }
  Ok(features)
}

/// The indexes of the five best-scoring classes, best first.
fn best_classes(scores: impl Iterator<Item = f64>) -> Vec<usize> {
  let mut scores: Vec<(usize, f64)> = scores.enumerate().collect();
  scores.sort_by(|a, b| b.1.total_cmp(&a.1));
  scores.iter().take(5).map(|(class, _)| *class).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
  a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[derive(Default)]
struct Accuracy {
  processed: u64,
  top1: u64,
  top5: u64,
}

impl Accuracy {
  fn add(&mut self, best_classes: &[usize], target: usize) {
    self.processed += 1;
    self.top1 += u64::from(best_classes.first() == Some(&target));
    self.top5 += u64::from(best_classes.contains(&target));
  }

  fn print(&self) {
    println!("Processed: {}", self.processed);
    println!("Top-1 accuracy: {}", self.top1 as f64 / self.processed as f64);
    println!("Top-5 accuracy: {}", self.top5 as f64 / self.processed as f64);
  }
}
