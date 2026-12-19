use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crossbeam_channel::{Receiver, Sender, unbounded};

use super::query::{self, Sign};
use crate::db::{Db, ImageCursor};
use crate::model::{Model, QueryError, is_http_url, is_text_query, split_multiplier};
use crate::search::{Cancelled, Query, Search, SearchError};
use crate::walk::PathFilter;

pub const BROWSE_PAGE_SIZE: usize = 25;
/// More than anyone scrolls through, while keeping search as fast and memory-flat as the CLI's on large libraries.
const MAX_SEARCH_RESULTS: usize = 1000;

#[derive(Clone, Debug, PartialEq)]
pub enum Request {
  /// Search by the query in the search field. Only a submitted query downloads the images its URLs link to, so that
  /// one being typed doesn't.
  Search { query: String, submitted: bool },
  /// List images, most recently modified first, after the cursor.
  Browse(Option<ImageCursor>),
}

#[derive(Debug, PartialEq)]
pub struct TuiResult {
  pub filepath: String,
  pub score: Option<f64>,
}

#[derive(Debug)]
pub struct Response {
  pub generation: u64,
  pub request: Request,
  pub outcome: Result<(Vec<TuiResult>, Option<ImageCursor>), String>,
  /// The terms of a search that it left out, and why.
  pub skipped: Vec<(String, Skipped)>,
}

/// Why a search left out one of its terms, which is a path or a URL.
#[derive(Clone, Debug, PartialEq)]
pub enum Skipped {
  NotFound,
  /// The URL is downloaded once the query is submitted.
  NotDownloaded,
  Failed(String),
}

type Outcome = (Vec<TuiResult>, Option<ImageCursor>, Vec<(String, Skipped)>);

pub struct Worker {
  requests: Option<Sender<(u64, Request, Arc<AtomicBool>)>>,
  cancel: Arc<AtomicBool>,
  thread: Option<std::thread::JoinHandle<()>>,
}

pub struct Context {
  pub db: Db,
  pub model: Model,
  pub filter: PathFilter,
  pub directory: String,
}

impl Worker {
  pub fn spawn<E: Send + 'static>(context: Context, events: Sender<E>, wrap: fn(Response) -> E) -> Self {
    let (requests, requests_rx) = unbounded();
    let thread = std::thread::spawn(move || {
      let load = || {
        context.model.load_text().ok();
      };
      run(&context, load, &requests_rx, |response| events.send(wrap(response)).is_ok());
    });
    Worker { requests: Some(requests), cancel: Arc::new(AtomicBool::new(false)), thread: Some(thread) }
  }

  /// Starts a request, cancelling the one in progress.
  pub fn request(&mut self, generation: u64, request: Request) {
    self.cancel.store(true, Ordering::Relaxed);
    self.cancel = Arc::new(AtomicBool::new(false));
    if let Some(requests) = &self.requests {
      requests.send((generation, request, Arc::clone(&self.cancel))).ok();
    }
  }
}

impl Drop for Worker {
  fn drop(&mut self) {
    self.cancel.store(true, Ordering::Relaxed);
    // Closing the channel stops the thread once the current request finishes.
    self.requests = None;
    if let Some(thread) = self.thread.take() {
      thread.join().ok();
    }
  }
}

/// Runs `load`, which loads the text model, alongside the requests.
fn run(
  context: &Context,
  load: impl FnOnce() + Send,
  requests: &Receiver<(u64, Request, Arc<AtomicBool>)>,
  send: impl Fn(Response) -> bool,
) {
  std::thread::scope(|scope| {
    // The text model takes a few hundred milliseconds to load, so it loads while the user types the first query.
    // That search waits for it rather than loading another; it reports the error if loading failed.
    let mut loading = Some(scope.spawn(load));
    let mut downloaded = HashSet::new();
    while let Ok(mut next) = requests.recv() {
      // Only the newest request matters; older ones have been cancelled.
      while let Ok(newer) = requests.try_recv() {
        next = newer;
      }
      let (generation, request, cancel) = next;
      if cancel.load(Ordering::Relaxed) {
        continue;
      }
      if matches!(request, Request::Search { .. })
        && let Some(loading) = loading.take()
      {
        loading.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
      }
      let outcome = handle(context, &request, &cancel, &mut downloaded);
      if matches!(outcome, Err(SearchError::Cancelled(_))) || cancel.load(Ordering::Relaxed) {
        continue;
      }
      let (outcome, skipped) = match outcome {
        Ok((results, cursor, skipped)) => (Ok((results, cursor)), skipped),
        Err(error) => (Err(error.to_string()), Vec::new()),
      };
      if !send(Response { generation, request, outcome, skipped }) {
        return;
      }
    }
  });
}

/// `downloaded` holds the URLs whose images were downloaded, which searches use without being submitted.
fn handle(
  context: &Context,
  request: &Request,
  cancel: &AtomicBool,
  downloaded: &mut HashSet<String>,
) -> Result<Outcome, SearchError> {
  let search =
    Search { db: &context.db, model: &context.model, filter: &context.filter, directory: &context.directory };
  match request {
    Request::Search { query: text, submitted } => {
      let mut terms = Vec::new();
      let mut skipped = Vec::new();
      for term in query::parse(text) {
        if cancel.load(Ordering::Relaxed) {
          return Err(Cancelled.into());
        }
        match image_skipped(&context.model, &term.text, *submitted, downloaded, cancel) {
          Some(reason) => skipped.push((term.text, reason)),
          None => terms.push(term),
        }
      }
      if terms.is_empty() {
        return Ok((Vec::new(), None, skipped));
      }
      let with = |sign| terms.iter().filter(|term| term.sign == sign).map(|term| term.text.clone()).collect::<Vec<_>>();
      let (main, add, subtract) = (with(None).concat(), with(Some(Sign::Add)), with(Some(Sign::Subtract)));
      let query = Query { query: &main, add: &add, subtract: &subtract };
      let results = search.search(&query, MAX_SEARCH_RESULTS, Some(cancel))?;
      let results =
        results.into_iter().map(|result| TuiResult { filepath: result.filepath, score: Some(result.score) });
      Ok((results.collect(), None, skipped))
    }
    Request::Browse(after) => {
      let (paths, cursor) = search.list_images(BROWSE_PAGE_SIZE, after.as_ref(), Some(cancel))?;
      Ok((paths.into_iter().map(|filepath| TuiResult { filepath, score: None }).collect(), cursor, Vec::new()))
    }
  }
}

/// Why the search has to leave out `term`, if it is an image that cannot be used. The model keeps the features of
/// each image it reads, so the search reads it only once.
fn image_skipped(
  model: &Model,
  term: &str,
  submitted: bool,
  downloaded: &mut HashSet<String>,
  cancel: &AtomicBool,
) -> Option<Skipped> {
  if is_text_query(term) {
    return None;
  }
  let (_, image) = split_multiplier(term);
  if is_http_url(image) && !submitted && !downloaded.contains(image) {
    return Some(Skipped::NotDownloaded);
  }
  match model.query_image_features(image, Some(cancel)) {
    Ok(_) => {
      if is_http_url(image) {
        downloaded.insert(image.to_string());
      }
      None
    }
    Err(QueryError::NotFound(_)) => Some(Skipped::NotFound),
    Err(error) => Some(Skipped::Failed(error.to_string())),
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::db::NewImage;
  use crate::model::download::ModelFiles;

  fn native(path: &str) -> String {
    path.replace('/', std::path::MAIN_SEPARATOR_STR)
  }

  /// A library of `count` images, the first one modified last, with a model that cannot be loaded.
  fn context(count: usize) -> Context {
    let db = Db::open_in_memory().unwrap();
    for index in 0..count {
      let filepath = native(&format!("/p/{index:02}.jpg"));
      let modified_at = (count - index) as f64;
      db.upsert_image(&NewImage { filepath: &filepath, modified_at, size: 1, vector: &[0; 4], hash: "h" }).unwrap();
    }
    Context {
      db,
      model: Model::new(ModelFiles::new(std::path::Path::new("/nonexistent")), crate::model::TextQueries::Many),
      filter: PathFilter::new(&[]).unwrap(),
      directory: native("/p"),
    }
  }

  /// Queues `requests` (generation, request, whether it was cancelled) and returns the worker's answers.
  fn answers(context: &Context, requests: Vec<(u64, Request, bool)>) -> Vec<Response> {
    let (sender, receiver) = unbounded();
    for (generation, request, cancelled) in requests {
      sender.send((generation, request, Arc::new(AtomicBool::new(cancelled)))).unwrap();
    }
    drop(sender);
    let responses = std::cell::RefCell::new(Vec::new());
    run(
      context,
      || {},
      &receiver,
      |response| {
        responses.borrow_mut().push(response);
        true
      },
    );
    responses.into_inner()
  }

  #[test]
  fn browses_a_page_at_a_time() {
    let context = context(BROWSE_PAGE_SIZE + 1);
    let cancel = AtomicBool::new(false);
    let (page, cursor, _) = handle(&context, &Request::Browse(None), &cancel, &mut HashSet::new()).unwrap();
    assert_eq!(page.len(), BROWSE_PAGE_SIZE);
    assert_eq!(page[0], TuiResult { filepath: native("/p/00.jpg"), score: None });
    assert!(cursor.is_some());
    let (page, cursor, _) = handle(&context, &Request::Browse(cursor), &cancel, &mut HashSet::new()).unwrap();
    assert_eq!(page, [TuiResult { filepath: native("/p/25.jpg"), score: None }]);
    assert_eq!(cursor, None);
  }

  fn search(query: &str, submitted: bool) -> Request {
    Request::Search { query: query.into(), submitted }
  }

  #[test]
  fn leaves_out_missing_images_and_urls_until_the_query_is_submitted() {
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().to_str().unwrap();
    let query = format!("./missing.jpg + 2:{folder} - https://example.com/cat.jpg");
    let responses = answers(&context(1), vec![(1, search(&query, false), false)]);
    assert_eq!((responses[0].generation, &responses[0].request), (1, &search(&query, false)));
    // Nothing is left to search by, so nothing is searched.
    assert_eq!(responses[0].outcome, Ok((Vec::new(), None)));
    assert_eq!(
      responses[0].skipped,
      [
        ("./missing.jpg".into(), Skipped::NotFound),
        (format!("2:{folder}"), Skipped::NotFound),
        ("https://example.com/cat.jpg".into(), Skipped::NotDownloaded)
      ]
    );
  }

  #[test]
  fn reports_images_that_cannot_be_read() {
    let directory = tempfile::tempdir().unwrap();
    let text = directory.path().join("notes.txt");
    std::fs::write(&text, "not an image").unwrap();
    let query = format!("file://{}", text.to_str().unwrap());
    let responses = answers(&context(1), vec![(1, search(&query, true), false)]);
    let [(term, Skipped::Failed(message))] = &responses[0].skipped[..] else { panic!("{:?}", responses[0].skipped) };
    assert_eq!(term, &query);
    assert!(message.contains("is not an image"), "{message}");
  }

  #[test]
  fn answers_only_the_newest_request() {
    let requests =
      vec![(1, Request::Browse(None), false), (2, search("cat", false), false), (3, Request::Browse(None), false)];
    let responses = answers(&context(2), requests);
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].generation, 3);
    assert_eq!(responses[0].outcome.as_ref().map(|(results, _)| results.len()), Ok(2));
  }

  #[test]
  fn does_not_answer_cancelled_requests() {
    let context = context(2);
    assert!(answers(&context, vec![(1, Request::Browse(None), true)]).is_empty());
    // A request cancelled while it runs stops with an error instead of finishing.
    let interrupted = handle(&context, &Request::Browse(None), &AtomicBool::new(true), &mut HashSet::new());
    assert!(matches!(interrupted, Err(SearchError::Cancelled(_))));
  }

  #[test]
  fn browses_while_the_model_loads_and_searches_once_it_has_loaded() {
    let (requests, requests_rx) = unbounded();
    let (responses, responses_rx) = unbounded();
    let (finish_loading, loading_finished) = unbounded::<()>();
    let request =
      move |generation, request| requests.send((generation, request, Arc::new(AtomicBool::new(false)))).unwrap();
    let timeout = std::time::Duration::from_secs(30);
    std::thread::scope(|scope| {
      let (requests_rx, responses, loading_finished) = (&requests_rx, &responses, &loading_finished);
      scope.spawn(move || {
        let context = context(2);
        let load = || {
          loading_finished.recv().ok();
        };
        run(&context, load, requests_rx, |response| responses.send(response).is_ok());
      });
      request(1, Request::Browse(None));
      assert_eq!(responses_rx.recv_timeout(timeout).unwrap().generation, 1);
      request(2, search("cat", false));
      assert!(responses_rx.recv_timeout(std::time::Duration::from_millis(200)).is_err());
      finish_loading.send(()).unwrap();
      assert_eq!(responses_rx.recv_timeout(timeout).unwrap().generation, 2);
      // Closing the channels stops the worker, and the loader if an assertion failed before it finished.
      drop((request, finish_loading));
    });
  }

  #[test]
  fn a_new_request_cancels_the_previous_one() {
    let (events, received) = unbounded();
    let mut worker = Worker::spawn(context(2), events, std::convert::identity);
    worker.request(1, Request::Browse(None));
    let first = Arc::clone(&worker.cancel);
    worker.request(2, Request::Browse(None));
    assert!(first.load(Ordering::Relaxed));
    assert!(!worker.cancel.load(Ordering::Relaxed));
    // The first request may have finished before it was cancelled; the newest one is always answered.
    let newest = std::iter::from_fn(|| received.recv_timeout(std::time::Duration::from_secs(30)).ok())
      .find(|response: &Response| response.generation == 2)
      .expect("the newest request is answered");
    assert_eq!(newest.outcome.map(|(results, _)| results.len()), Ok(2));
  }
}
