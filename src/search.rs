use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};

use crate::db::{Db, ImageCursor};
use crate::model::{FeatureVector, Model, QueryError, is_file_path, query_file, split_multiplier};
use crate::walk::PathFilter;

#[derive(Clone, Debug, PartialEq)]
pub struct SearchResult {
  pub filepath: String,
  pub score: f64,
  /// The hash and size of the file, which are the same for its copies.
  content: (String, i64),
}

/// Results rank by descending score, then by path.
impl Ord for SearchResult {
  fn cmp(&self, other: &Self) -> CmpOrdering {
    other.score.total_cmp(&self.score).then_with(|| self.filepath.cmp(&other.filepath))
  }
}

impl PartialOrd for SearchResult {
  fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
    Some(self.cmp(other))
  }
}

impl Eq for SearchResult {}

#[derive(Debug, thiserror::Error)]
#[error("cancelled")]
pub struct Cancelled;

#[derive(Debug, thiserror::Error)]
pub enum SearchError {
  #[error(transparent)]
  Query(#[from] QueryError),
  #[error(transparent)]
  Cancelled(#[from] Cancelled),
  #[error(transparent)]
  Other(#[from] anyhow::Error),
}

pub struct Search<'a> {
  pub db: &'a Db,
  pub model: &'a Model,
  pub filter: &'a PathFilter,
  pub directory: &'a str,
}

pub struct Query<'a> {
  pub query: &'a str,
  pub add: &'a [String],
  pub subtract: &'a [String],
}

fn check(cancel: Option<&AtomicBool>) -> Result<(), Cancelled> {
  match cancel {
    Some(flag) if flag.load(Ordering::Relaxed) => Err(Cancelled),
    _ => Ok(()),
  }
}

impl Search<'_> {
  /// Returns the `top_k` best matches, best first.
  pub fn search(
    &self,
    query: &Query<'_>,
    top_k: usize,
    cancel: Option<&AtomicBool>,
  ) -> Result<Vec<SearchResult>, SearchError> {
    let positive: Vec<String> = std::iter::once(query.query.to_string()).chain(query.add.iter().cloned()).collect();
    check(cancel)?;
    let positive_features = self.model.query_features(&positive)?;
    check(cancel)?;
    let negative_features = self.model.query_features(query.subtract)?;
    check(cancel)?;
    let features: FeatureVector = positive_features.iter().zip(&negative_features).map(|(p, n)| p - n).collect();

    let cwd = std::env::current_dir().map_err(|error| anyhow!("cannot get the current directory: {error}"))?;
    let excluded = query_image_paths(&cwd, positive.iter().chain(query.subtract));
    self.rank(&features, &excluded, top_k, cancel)
  }

  fn rank(
    &self,
    features: &[f64],
    excluded: &HashSet<String>,
    top_k: usize,
    cancel: Option<&AtomicBool>,
  ) -> Result<Vec<SearchResult>, SearchError> {
    let query = crate::vector::Query::new(features);
    let rankings = self
      .db
      .scan_vectors(
        self.directory,
        || (Ranking::new(top_k), 0usize),
        |(ranking, rows), filepath, vector, (hash, size)| {
          *rows += 1;
          if rows.is_multiple_of(4096) {
            check(cancel)?;
          }
          let score = query.score(vector);
          // Matching the exclusions is slow next to scoring, so only images that would be ranked are matched.
          if ranking.admits(score, filepath)
            && !self.filter.is_excluded(filepath, self.directory)
            && !excluded.contains(filepath)
          {
            ranking.push(SearchResult { filepath: filepath.to_string(), score, content: (hash.to_string(), size) });
          }
          Ok(())
        },
      )
      .map_err(|error| match error.downcast::<Cancelled>() {
        Ok(cancelled) => SearchError::Cancelled(cancelled),
        Err(error) => SearchError::Other(error),
      })?;
    let mut ranked = Ranking::new(top_k);
    for (ranking, _) in rankings {
      for result in ranking.into_sorted() {
        ranked.push(result);
      }
    }
    check(cancel)?;
    Ok(ranked.into_sorted())
  }

  /// Lists up to `limit` images, most recently modified first, continuing after `after`. The
  /// returned cursor is set when more images follow.
  pub fn list_images(
    &self,
    limit: usize,
    after: Option<&ImageCursor>,
    cancel: Option<&AtomicBool>,
  ) -> Result<(Vec<String>, Option<ImageCursor>), SearchError> {
    let mut results = Vec::new();
    let mut last: Option<ImageCursor> = None;
    let mut has_more = false;
    self
      .db
      .for_each_filepath(self.directory, after, |filepath, modified_at| {
        check(cancel)?;
        if self.filter.is_excluded(filepath, self.directory) {
          return Ok(true);
        }
        if results.len() == limit {
          has_more = true;
          return Ok(false);
        }
        results.push(filepath.to_string());
        last = Some(ImageCursor { modified_at, filepath: filepath.to_string() });
        Ok(true)
      })
      .map_err(|error| match error.downcast::<Cancelled>() {
        Ok(cancelled) => SearchError::Cancelled(cancelled),
        Err(error) => SearchError::Other(error),
      })?;
    Ok((results, if has_more { last } else { None }))
  }
}

/// Keeps the best `limit` results seen so far, with one result for all copies of an image.
struct Ranking {
  limit: usize,
  // A max-heap under `SearchResult`'s ordering keeps the worst retained result on top.
  heap: BinaryHeap<SearchResult>,
}

impl Ranking {
  fn new(limit: usize) -> Self {
    Ranking { limit, heap: BinaryHeap::new() }
  }

  fn admits(&self, score: f64, filepath: &str) -> bool {
    if self.heap.len() < self.limit {
      return true;
    }
    self
      .heap
      .peek()
      .is_some_and(|worst| score > worst.score || (score == worst.score && filepath < worst.filepath.as_str()))
  }

  fn push(&mut self, result: SearchResult) {
    if !self.admits(result.score, &result.filepath) {
      return;
    }
    if let Some(copy) = self.heap.iter().find(|other| other.content == result.content) {
      if *copy <= result {
        return;
      }
      self.heap.retain(|other| other.content != result.content);
    } else if self.heap.len() == self.limit {
      self.heap.pop();
    }
    self.heap.push(result);
  }

  fn into_sorted(self) -> Vec<SearchResult> {
    self.heap.into_sorted_vec()
  }
}

/// The absolute paths of the local images among `queries`, as the model reads them.
fn query_image_paths<'a>(cwd: &Path, queries: impl Iterator<Item = &'a String>) -> HashSet<String> {
  queries
    .map(|query| split_multiplier(query).1)
    .filter(|query| is_file_path(query))
    .map(|query| absolute_path(cwd, &query_file(query)).to_string_lossy().into_owned())
    .collect()
}

/// Joins `path` to `cwd` and normalizes `.` and `..` lexically.
pub fn absolute_path(cwd: &Path, path: &str) -> PathBuf {
  let joined = cwd.join(path);
  let mut normalized = PathBuf::new();
  for component in joined.components() {
    match component {
      Component::CurDir => {}
      Component::ParentDir => {
        normalized.pop();
      }
      component => normalized.push(component),
    }
  }
  normalized
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::model::VECTOR_SIZE;

  fn vector(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    crate::vector::encode(&values.into_iter().collect::<Vec<_>>())
  }

  /// The exclusions split paths at the platform's separator.
  fn native(path: &str) -> String {
    path.replace('/', std::path::MAIN_SEPARATOR_STR)
  }

  fn features() -> FeatureVector {
    std::iter::once(1.0).chain(std::iter::repeat_n(0.0, VECTOR_SIZE - 1)).collect()
  }

  /// The vector of an image that scores `score` against [`features`].
  fn scoring(score: f32) -> Vec<u8> {
    vector(std::iter::once(score).chain(std::iter::repeat_n(0.0, VECTOR_SIZE - 1)))
  }

  fn insert(db: &Db, path: &str, modified_at: f64, vector: &[u8]) {
    let image = crate::db::NewImage { filepath: &native(path), modified_at, size: 1, vector, hash: path };
    db.upsert_image(&image).unwrap();
  }

  fn model() -> Model {
    Model::new(crate::model::download::ModelFiles::new(Path::new("/nonexistent")), crate::model::TextQueries::Many)
  }

  #[test]
  fn ranking_keeps_the_global_top_results_with_path_tiebreaks() {
    let mut ranking = Ranking::new(3);
    for (score, path) in [(0.1, "e"), (0.9, "b"), (0.5, "c"), (0.9, "a"), (0.2, "d"), (0.5, "a2")] {
      ranking.push(SearchResult { filepath: path.into(), score, content: (path.into(), 1) });
    }
    let results: Vec<_> = ranking.into_sorted().into_iter().map(|result| result.filepath).collect();
    assert_eq!(results, ["a", "b", "a2"]);
  }

  #[test]
  fn ranking_keeps_one_of_the_copies_of_an_image() {
    let mut ranking = Ranking::new(2);
    let images =
      [(0.9, "b", "cat", 1), (0.9, "a", "cat", 1), (0.9, "c", "cat", 1), (0.5, "d", "dog", 1), (0.7, "e", "cat", 2)];
    for (score, path, hash, size) in images {
      ranking.push(SearchResult { filepath: path.into(), score, content: (hash.into(), size) });
    }
    let results: Vec<_> = ranking.into_sorted().into_iter().map(|result| result.filepath).collect();
    assert_eq!(results, ["a", "e"]);
  }

  #[cfg(unix)]
  #[test]
  fn absolute_path_normalizes_like_python() {
    let cwd = Path::new("/home/user/photos");
    assert_eq!(absolute_path(cwd, "./cat.jpg"), Path::new("/home/user/photos/cat.jpg"));
    assert_eq!(absolute_path(cwd, "../cat.jpg"), Path::new("/home/user/cat.jpg"));
    assert_eq!(absolute_path(cwd, "/tmp//a/./b.jpg"), Path::new("/tmp/a/b.jpg"));
  }

  #[cfg(unix)]
  #[test]
  fn excludes_query_images_with_multipliers_and_file_urls() {
    let queries = ["./cat.jpg", "0.5:./dog.jpg", "file:///tmp/bird.jpg", "kitty", "2:kitty", "https://x/y.jpg"];
    let queries = queries.map(String::from);
    let mut paths: Vec<String> = query_image_paths(Path::new("/home/user"), queries.iter()).into_iter().collect();
    paths.sort();
    assert_eq!(paths, ["/home/user/cat.jpg", "/home/user/dog.jpg", "/tmp/bird.jpg"]);
  }

  #[test]
  fn ranks_only_images_that_are_neither_excluded_nor_part_of_the_query() {
    let db = Db::open_in_memory().unwrap();
    for (path, score) in [
      ("/p/private/a.jpg", 6.0),
      ("/p/.hidden.jpg", 5.0),
      ("/p/query.jpg", 4.0),
      ("/elsewhere/a.jpg", 3.0),
      ("/p/b.jpg", 1.0),
      ("/p/a.jpg", 2.0),
    ] {
      insert(&db, path, 1.0, &scoring(score));
    }
    let (model, filter) = (model(), PathFilter::new(&["private/".into()]).unwrap());
    let search = Search { db: &db, model: &model, filter: &filter, directory: &native("/p") };
    let query_images = HashSet::from([native("/p/query.jpg")]);
    // stored vectors are quantized, so scores are rounded to compare them
    let ranked = |top_k| {
      let results = search.rank(&features(), &query_images, top_k, None).unwrap();
      results.into_iter().map(|result| (result.filepath, (result.score * 1e6).round() / 1e6)).collect::<Vec<_>>()
    };
    assert_eq!(ranked(1), [(native("/p/a.jpg"), 2.0)]);
    assert_eq!(ranked(10), [(native("/p/a.jpg"), 2.0), (native("/p/b.jpg"), 1.0)]);
  }

  #[test]
  fn cancelled_searches_and_listings_fail_instead_of_returning_results() {
    let db = Db::open_in_memory().unwrap();
    // enough images for the scan to check for the cancellation before it reaches the last one
    for index in 0..4096 {
      insert(&db, &format!("/p/{index}.jpg"), 1.0, &scoring(1.0));
    }
    let (model, filter) = (model(), PathFilter::new(&[]).unwrap());
    let search = Search { db: &db, model: &model, filter: &filter, directory: &native("/p") };
    let cancel = AtomicBool::new(true);
    // the search is cancelled before it needs the model, which is missing here
    let query = Query { query: "cat", add: &[], subtract: &[] };
    assert!(matches!(search.search(&query, 10, Some(&cancel)), Err(SearchError::Cancelled(_))));
    assert!(matches!(search.rank(&features(), &HashSet::new(), 10, Some(&cancel)), Err(SearchError::Cancelled(_))));
    assert!(matches!(search.list_images(10, None, Some(&cancel)), Err(SearchError::Cancelled(_))));
  }

  #[test]
  fn lists_images_with_exclusions_applied_before_the_limit() {
    let db = Db::open_in_memory().unwrap();
    for (path, modified_at) in [("/p/a.jpg", 5.0), ("/p/.hidden.jpg", 4.0), ("/p/b.jpg", 3.0), ("/p/c.jpg", 2.0)] {
      insert(&db, path, modified_at, &[0; 4]);
    }
    let (model, filter) = (model(), PathFilter::new(&[]).unwrap());
    let search = Search { db: &db, model: &model, filter: &filter, directory: &native("/p") };
    let (page, cursor) = search.list_images(2, None, None).unwrap();
    assert_eq!(page, [native("/p/a.jpg"), native("/p/b.jpg")]);
    let (page, cursor) = search.list_images(2, cursor.as_ref(), None).unwrap();
    assert_eq!(page, [native("/p/c.jpg")]);
    assert!(cursor.is_none());
  }
}
