//! Input events update the state and return [`Effect`]s (searches to start, paths to copy, ...) for the event loop to
//! carry out, which keeps this module free of I/O and easy to test.

use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::complete;
use super::query::{self, Term};
use super::worker::{Request, Response, Skipped, TuiResult};
use crate::db::ImageCursor;
use crate::model::{is_file_path, split_multiplier};

pub const DEBOUNCE: Duration = Duration::from_millis(250);
const NOTIFICATION_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
  Search,
  Results,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
  Grid,
  Detail,
}

#[derive(Debug, PartialEq)]
pub enum Effect {
  Request(u64, Request),
  /// List a folder, for [`App::listed`].
  List(String),
  CopyPath(String),
  CopyImage(String),
  Download(String),
  Quit,
}

#[derive(Debug)]
pub struct Notification {
  pub title: String,
  pub message: String,
  pub error: bool,
  pub expires: Instant,
}

#[derive(Debug, Default)]
pub struct Input {
  pub text: String,
  /// The cursor position, in characters.
  pub cursor: usize,
  /// Whether the whole text is selected, so that typing replaces it.
  pub selected: bool,
}

impl Input {
  fn byte_index(&self, chars: usize) -> usize {
    self.text.char_indices().nth(chars).map_or(self.text.len(), |(index, _)| index)
  }

  fn len(&self) -> usize {
    self.text.chars().count()
  }

  fn select_all(&mut self) {
    self.selected = !self.text.is_empty();
    self.cursor = self.len();
  }

  /// Removes the characters from `start` to `end` and puts the cursor where they were.
  fn remove(&mut self, start: usize, end: usize) {
    let range = self.byte_index(start)..self.byte_index(end);
    self.text.replace_range(range, "");
    self.cursor = start;
  }

  /// Where the word before the cursor starts. As in readline's word commands, words are runs of letters and digits.
  fn word_start(&self) -> usize {
    let before: Vec<char> = self.text.chars().take(self.cursor).collect();
    let mut chars = before.into_iter().rev().peekable();
    let mut start = self.cursor;
    while chars.next_if(|c| !c.is_alphanumeric()).is_some() {
      start -= 1;
    }
    while chars.next_if(|c| c.is_alphanumeric()).is_some() {
      start -= 1;
    }
    start
  }

  /// Where the word after the cursor ends.
  fn word_end(&self) -> usize {
    let mut chars = self.text.chars().skip(self.cursor).peekable();
    let mut end = self.cursor;
    while chars.next_if(|c| !c.is_alphanumeric()).is_some() {
      end += 1;
    }
    while chars.next_if(|c| c.is_alphanumeric()).is_some() {
      end += 1;
    }
    end
  }

  /// Applies an editing key; returns whether the query changed, or `None` if the key is not an
  /// editing key.
  fn edit(&mut self, key: &KeyEvent) -> Option<bool> {
    let control = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    // Terminals send Ctrl or Alt (Option on macOS) with Backspace, Delete, and the arrows to act on whole words.
    let word = control || alt;
    let before = self.query().to_string();
    let typed = matches!(key.code, KeyCode::Char(_)) && !control && !alt;
    let deletes = matches!(key.code, KeyCode::Backspace | KeyCode::Delete)
      || (control && matches!(key.code, KeyCode::Char('h' | 'd')));
    // Typing or deleting replaces the selection; any other key just drops it.
    if std::mem::take(&mut self.selected) && (typed || deletes) {
      self.text.clear();
      self.cursor = 0;
      if !typed {
        return Some(self.query() != before);
      }
    }
    match key.code {
      KeyCode::Char('a') if control => self.cursor = 0,
      KeyCode::Char('e') if control => self.cursor = self.len(),
      KeyCode::Char('b') if control => self.cursor = self.cursor.saturating_sub(1),
      KeyCode::Char('f') if control => self.cursor = (self.cursor + 1).min(self.len()),
      KeyCode::Char('b') if alt => self.cursor = self.word_start(),
      KeyCode::Char('f') if alt => self.cursor = self.word_end(),
      KeyCode::Char('u') if control => self.remove(0, self.cursor),
      KeyCode::Char('k') if control => self.remove(self.cursor, self.len()),
      KeyCode::Char('w') if control => {
        let end = self.byte_index(self.cursor);
        let trimmed = self.text[..end].trim_end();
        let start = trimmed.trim_end_matches(|c: char| !c.is_whitespace()).len();
        self.remove(self.text[..start].chars().count(), self.cursor);
      }
      KeyCode::Char('d') if alt => self.remove(self.cursor, self.word_end()),
      KeyCode::Char(c) if typed => {
        let index = self.byte_index(self.cursor);
        self.text.insert(index, c);
        self.cursor += 1;
      }
      KeyCode::Backspace if word => self.remove(self.word_start(), self.cursor),
      KeyCode::Delete if word => self.remove(self.cursor, self.word_end()),
      KeyCode::Backspace => self.remove(self.cursor.saturating_sub(1), self.cursor),
      KeyCode::Char('h') if control => self.remove(self.cursor.saturating_sub(1), self.cursor),
      KeyCode::Delete => self.remove(self.cursor, (self.cursor + 1).min(self.len())),
      KeyCode::Char('d') if control => self.remove(self.cursor, (self.cursor + 1).min(self.len())),
      KeyCode::Left if word => self.cursor = self.word_start(),
      KeyCode::Right if word => self.cursor = self.word_end(),
      KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
      KeyCode::Right => self.cursor = (self.cursor + 1).min(self.len()),
      KeyCode::Home => self.cursor = 0,
      KeyCode::End => self.cursor = self.len(),
      _ => return None,
    }
    Some(self.query() != before)
  }

  pub fn query(&self) -> &str {
    self.text.trim()
  }
}

/// The paths that the path at the cursor completes to, shown under the search field while it is typed.
#[derive(Debug, PartialEq)]
pub struct Completions {
  pub paths: Vec<String>,
  pub selected: Option<usize>,
}

/// Grid geometry from the last frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct GridGeometry {
  pub columns: usize,
  pub viewport_rows: usize,
}

pub struct App {
  /// The searched directory, which relative query paths start from.
  root: String,
  /// The searched directory, with the home directory abbreviated to `~`.
  pub directory: String,
  pub input: Input,
  pub focus: Focus,
  pub view: View,
  pub results: Vec<TuiResult>,
  pub selected: usize,
  /// Whether the footer shows the selected image's path.
  pub show_selected_path: bool,
  /// The input's border title: "Searching…", "Loading…", or "No results".
  pub status: Option<&'static str>,
  /// Whether the results are ranked search results rather than browsed images.
  pub ranked: bool,
  /// The terms that the last search left out, and why.
  pub skipped: Vec<(String, Skipped)>,
  pub completions: Option<Completions>,
  /// The folder of the path at the cursor and what it holds, which its completions come from as the path is typed.
  listing: Option<(String, Vec<String>)>,
  /// The folder being listed, which is not listed again until it is.
  listing_folder: Option<String>,
  pub notifications: Vec<Notification>,
  /// The first visible line of the grid.
  pub scroll: usize,
  /// Set when the selection moved and the grid should scroll it into view.
  pub reveal_selection: bool,
  pub grid: GridGeometry,
  /// Thumbnails shown on each side of the selection in the detail view's filmstrip.
  pub filmstrip_neighbors: usize,
  remaining: Vec<TuiResult>,
  next_cursor: Option<ImageCursor>,
  generation: u64,
  loading_more: bool,
  /// Set when a page failed to load, so that frames stop requesting it until the user scrolls or presses a key.
  page_failed: bool,
  pending_detail_advance: bool,
  batch_size: usize,
  debounce: Option<Instant>,
}

impl App {
  /// The returned effects start browsing all images.
  pub fn new(root: String, directory: String, batch_size: usize) -> (Self, Vec<Effect>) {
    let mut app = App {
      root,
      directory,
      input: Input::default(),
      focus: Focus::Search,
      view: View::Grid,
      results: Vec::new(),
      selected: 0,
      show_selected_path: false,
      status: None,
      ranked: false,
      skipped: Vec::new(),
      completions: None,
      listing: None,
      listing_folder: None,
      notifications: Vec::new(),
      scroll: 0,
      reveal_selection: false,
      grid: GridGeometry { columns: 1, viewport_rows: 1 },
      filmstrip_neighbors: 0,
      remaining: Vec::new(),
      next_cursor: None,
      generation: 0,
      loading_more: false,
      page_failed: false,
      pending_detail_advance: false,
      batch_size,
      debounce: None,
    };
    let effects = app.begin_search(String::new(), false);
    (app, effects)
  }

  pub fn selected_result(&self) -> Option<&TuiResult> {
    self.results.get(self.selected)
  }

  /// When the next timer-driven update is due.
  pub fn next_deadline(&self) -> Option<Instant> {
    self.notifications.iter().map(|notification| notification.expires).chain(self.debounce).min()
  }

  /// Fires the debounced search and expires notifications.
  pub fn tick(&mut self, now: Instant) -> Vec<Effect> {
    self.notifications.retain(|notification| notification.expires > now);
    if self.debounce.is_some_and(|deadline| deadline <= now) {
      self.debounce = None;
      return self.begin_search(self.input.query().to_string(), false);
    }
    Vec::new()
  }

  pub fn notify(&mut self, title: impl Into<String>, message: impl Into<String>, error: bool) {
    self.notifications.push(Notification {
      title: title.into(),
      message: message.into(),
      error,
      expires: Instant::now() + NOTIFICATION_TIMEOUT,
    });
  }

  fn begin_search(&mut self, query: String, submitted: bool) -> Vec<Effect> {
    self.generation += 1;
    self.pending_detail_advance = false;
    self.loading_more = false;
    self.page_failed = false;
    self.next_cursor = None;
    self.remaining.clear();
    self.status = Some("Searching…");
    let request =
      if query::parse(&query).is_empty() { Request::Browse(None) } else { Request::Search { query, submitted } };
    vec![Effect::Request(self.generation, request)]
  }

  /// Whether the query has no terms, so that all images are browsed.
  fn browsing(&self) -> bool {
    query::parse(self.input.query()).is_empty()
  }

  pub fn on_response(&mut self, response: Response) -> Vec<Effect> {
    let (current, append) = match &response.request {
      Request::Search { query, .. } => (self.input.query() == query, false),
      Request::Browse(after) => (self.browsing(), after.is_some()),
    };
    if response.generation != self.generation || !current {
      return Vec::new();
    }
    let ranked = matches!(response.request, Request::Search { .. });
    if !append {
      self.skipped = response.skipped;
    }
    match response.outcome {
      // A search that left out every term searched nothing, so the results stay until one of them can be used.
      Ok(_) if ranked && query::parse(self.input.query()).len() == self.skipped.len() => {
        self.status = None;
        Vec::new()
      }
      Ok((results, next_cursor)) => {
        let has_results = !results.is_empty();
        self.show_results(results, next_cursor, append, ranked);
        if !append && !has_results {
          self.status = Some("No results");
        }
        Vec::new()
      }
      Err(message) => {
        self.loading_more = false;
        self.page_failed = append;
        self.pending_detail_advance = false;
        self.status = None;
        let title = if append { "Unable to load more images" } else { "Search failed" };
        self.notify(title, message, true);
        Vec::new()
      }
    }
  }

  fn show_results(
    &mut self,
    mut results: Vec<TuiResult>,
    next_cursor: Option<ImageCursor>,
    append: bool,
    ranked: bool,
  ) {
    if !append {
      self.show_selected_path = false;
      self.results.clear();
      if ranked && results.len() > self.batch_size {
        self.remaining = results.split_off(self.batch_size);
      }
    }
    let appended = !results.is_empty();
    self.results.extend(results);
    self.next_cursor = next_cursor;
    self.loading_more = false;
    self.ranked = ranked;
    self.status = None;
    if append && self.pending_detail_advance {
      self.pending_detail_advance = false;
      // `after_frame` loads the next page if the advanced selection needs it.
      if appended && self.view == View::Detail {
        self.selected += 1;
      }
    }
    if !append {
      self.scroll = 0;
      self.selected = 0;
    }
    if self.view == View::Detail {
      self.show_selected_path = true;
    }
  }

  /// Shows more results when the user nears the end of the loaded ones.
  fn load_more(&mut self) -> Vec<Effect> {
    if self.loading_more
      || (self.view == View::Detail
        && !self.pending_detail_advance
        && self.selected + self.filmstrip_neighbors + 1 < self.results.len())
    {
      return Vec::new();
    }
    if !self.browsing() {
      if self.remaining.is_empty() || !self.ranked {
        return Vec::new();
      }
      let count = self.batch_size.min(self.remaining.len());
      let batch: Vec<TuiResult> = self.remaining.drain(..count).collect();
      self.show_results(batch, None, true, true);
      return Vec::new();
    }
    let Some(cursor) = self.next_cursor.clone() else { return Vec::new() };
    self.loading_more = true;
    self.status = Some("Loading…");
    vec![Effect::Request(self.generation, Request::Browse(Some(cursor)))]
  }

  /// Call after each frame: loads more results once the grid is scrolled near its end or the detail view nears the
  /// last loaded result.
  pub fn after_frame(&mut self, grid_lines: usize) -> Vec<Effect> {
    if self.page_failed {
      return Vec::new();
    }
    match self.view {
      View::Grid => {
        let max_scroll = grid_lines.saturating_sub(self.grid.viewport_rows);
        if max_scroll.saturating_sub(self.scroll) <= self.grid.viewport_rows && !self.results.is_empty() {
          return self.load_more();
        }
        Vec::new()
      }
      View::Detail => self.load_more(),
    }
  }

  /// Why the search may differ from what the query asks for, as the images in it that the search left out.
  pub fn hint(&self) -> Option<String> {
    let reasons: Vec<&Skipped> = query::parse(self.input.query())
      .iter()
      .filter_map(|term| self.skipped.iter().find(|(skipped, _)| *skipped == term.text).map(|(_, reason)| reason))
      .collect();
    if reasons.contains(&&Skipped::NotDownloaded) {
      return Some("Press Enter to search by the URL".into());
    }
    match reasons[..] {
      [] => None,
      [Skipped::Failed(message)] => Some(message.clone()),
      [Skipped::NotFound] => Some("Image not found".into()),
      _ if reasons.iter().all(|reason| **reason == Skipped::NotFound) => {
        Some(format!("{} images not found", reasons.len()))
      }
      _ => Some(format!("{} images ignored", reasons.len())),
    }
  }

  fn can_act_on_selection(&self) -> bool {
    self.selected_result().is_some() && (self.view == View::Detail || self.focus == Focus::Results)
  }

  /// The keys the footer shows, ending with the one that quits; those before it are the less needed the further
  /// right they are. Moving through the results needs no hint: arrows are what everyone tries.
  pub fn hotkeys(&self) -> Vec<(String, &'static str)> {
    let search_focused = self.focus == Focus::Search;
    let mut keys: Vec<(String, &'static str)> = match (search_focused, &self.completions) {
      (true, Some(_)) => vec![("Up/Down".into(), "Select path"), ("Esc".into(), "Close")],
      (true, None) => vec![("Down".into(), "Browse")],
      (false, _) => vec![("/".into(), "Search")],
    };
    let toggle = if search_focused {
      "^O"
    } else if self.view == View::Detail {
      "Esc"
    } else {
      "o"
    };
    keys.push((toggle.into(), if self.view == View::Detail { "Grid" } else { "Preview" }));
    if self.can_act_on_selection() {
      if !search_focused {
        keys.push(("+/-".into(), "More/less like this"));
      }
      for (key, label) in [("y", "Copy"), ("p", "Copy path"), ("s", "Download")] {
        keys.push((if search_focused { format!("^{}", key.to_uppercase()) } else { key.into() }, label));
      }
    }
    keys.push(("^C".into(), "Quit"));
    keys
  }

  pub fn on_key(&mut self, key: KeyEvent) -> Vec<Effect> {
    self.page_failed = false;
    let control = key.modifiers.contains(KeyModifiers::CONTROL);
    let search_focused = self.focus == Focus::Search;
    let plain = |c: char| key.code == KeyCode::Char(c) && !control;
    let chord = |c: char| key.code == KeyCode::Char(c) && control;
    // Plain letter bindings only apply outside the search field, where letters are typed instead.
    let bound = |c: char| chord(c) || (!search_focused && plain(c));

    if chord('c') {
      return vec![Effect::Quit];
    }
    if (chord('f') || plain('/')) && !search_focused {
      self.focus_search();
      return Vec::new();
    }
    if bound('o') {
      self.toggle_view();
      return self.load_more_if_detail();
    }
    if bound('y') || bound('p') || bound('s') {
      if !self.can_act_on_selection() {
        return Vec::new();
      }
      let filepath = self.selected_result().expect("checked above").filepath.clone();
      return vec![match key.code {
        KeyCode::Char('y') => Effect::CopyImage(filepath),
        KeyCode::Char('p') => Effect::CopyPath(filepath),
        _ => Effect::Download(filepath),
      }];
    }

    if search_focused {
      return self.on_search_key(key);
    }
    if (plain('+') || plain('-')) && self.can_act_on_selection() {
      return self.search_like_selected(key.code == KeyCode::Char('+'));
    }
    match (self.view, key.code) {
      (_, KeyCode::Esc) if self.view == View::Detail => {
        self.toggle_view();
        Vec::new()
      }
      (View::Grid, KeyCode::Enter) => {
        self.toggle_view();
        self.load_more_if_detail()
      }
      (View::Grid, KeyCode::Left | KeyCode::Char('h')) => self.move_by(-1),
      (View::Grid, KeyCode::Right | KeyCode::Char('l')) => self.move_by(1),
      (View::Grid, KeyCode::Down | KeyCode::Char('j')) => self.move_by(self.grid.columns as isize),
      (View::Grid, KeyCode::Char('k')) => self.move_by(-(self.grid.columns as isize)),
      (View::Grid, KeyCode::Up) => {
        if self.selected < self.grid.columns {
          self.focus_search();
          Vec::new()
        } else {
          self.move_by(-(self.grid.columns as isize))
        }
      }
      (View::Detail, KeyCode::Left | KeyCode::Char('h')) => self.move_detail(-1),
      (View::Detail, KeyCode::Right | KeyCode::Char('l')) => self.move_detail(1),
      (View::Detail, KeyCode::Up) => {
        self.focus_search();
        Vec::new()
      }
      _ => Vec::new(),
    }
  }

  /// Selects the query so that typing starts a new one, as text fields do when focused from the keyboard.
  fn focus_search(&mut self) {
    self.completions = None;
    self.focus = Focus::Search;
    self.input.select_all();
  }

  fn on_search_key(&mut self, key: KeyEvent) -> Vec<Effect> {
    if let Some(completions) = &mut self.completions {
      let last = completions.paths.len() - 1;
      match (key.code, completions.selected) {
        (KeyCode::Down, selected) => {
          completions.selected = Some(selected.map_or(0, |index| (index + 1).min(last)));
          return Vec::new();
        }
        (KeyCode::Up, Some(index)) => {
          completions.selected = index.checked_sub(1);
          return Vec::new();
        }
        (KeyCode::Enter, Some(index)) => {
          let path = completions.paths.swap_remove(index);
          return self.complete_to(&path);
        }
        (KeyCode::Esc, _) => {
          self.completions = None;
          return Vec::new();
        }
        _ => {}
      }
    }
    match key.code {
      KeyCode::Tab => {
        // Esc or Enter may have closed the completions.
        let effects = if self.completions.is_none() { self.refresh_completions() } else { Vec::new() };
        match self.tab_completion() {
          Some(path) => self.complete_to(&path),
          None => effects,
        }
      }
      KeyCode::Enter => {
        self.debounce = None;
        self.completions = None;
        self.begin_search(self.input.query().to_string(), true)
      }
      KeyCode::Down | KeyCode::Esc => {
        self.pending_detail_advance = false;
        self.focus = Focus::Results;
        if self.view == View::Grid {
          self.reveal_selection = true;
          self.show_selected_path |= !self.results.is_empty();
        }
        Vec::new()
      }
      _ => {
        if self.input.edit(&key) == Some(true) {
          self.debounce = Some(Instant::now() + DEBOUNCE);
        }
        self.refresh_completions()
      }
    }
  }

  /// The term the cursor is in or at the end of.
  fn term_at_cursor(&self) -> Option<Term> {
    let cursor = self.input.cursor;
    query::parse(&self.input.text).into_iter().find(|term| term.span.start <= cursor && cursor <= term.span.end)
  }

  /// The path the cursor is in, without its multiplier, to complete.
  pub fn completion_target(&self) -> Option<String> {
    let term = self.term_at_cursor()?;
    let (_, path) = split_multiplier(&term.text);
    (is_file_path(path) && !path.starts_with("file://")).then(|| path.to_string())
  }

  /// Keeps `names`, which [`Effect::List`] listed in `folder`, if the path at the cursor is still in it.
  pub fn listed(&mut self, folder: String, names: Vec<String>) -> Vec<Effect> {
    if self.listing_folder.as_ref() == Some(&folder) {
      self.listing_folder = None;
    }
    if self.completion_target().as_deref().and_then(complete::split).is_none_or(|(current, _)| current != folder) {
      return Vec::new();
    }
    self.listing = Some((folder, names));
    self.refresh_completions()
  }

  /// Shows what the path at the cursor completes to, listing its folder if it has not been. Leaving the folder drops
  /// its listing, so that coming back lists it again.
  fn refresh_completions(&mut self) -> Vec<Effect> {
    self.completions = None;
    let target = self.completion_target();
    let split = target.as_deref().and_then(complete::split);
    if self.listing.as_ref().is_some_and(|(listed, _)| split.is_none_or(|(folder, _)| folder != listed)) {
      self.listing = None;
    }
    let (Some(target), Some((folder, start))) = (target.as_deref(), split) else { return Vec::new() };
    match &self.listing {
      Some((listed, names)) if listed == folder => {
        let paths: Vec<String> = complete::matching(names, start).map(|name| format!("{folder}{name}")).collect();
        if !paths.is_empty() && paths != [target] {
          self.completions = Some(Completions { paths, selected: None });
        }
        Vec::new()
      }
      _ if self.listing_folder.as_deref() == Some(folder) => Vec::new(),
      _ => {
        self.listing_folder = Some(folder.to_string());
        vec![Effect::List(folder.to_string())]
      }
    }
  }

  /// The path that Tab completes the path at the cursor to: the selected completion, or the first one.
  fn tab_completion(&self) -> Option<String> {
    let completions = self.completions.as_ref()?;
    Some(completions.paths[completions.selected.unwrap_or(0)].clone())
  }

  /// The rest of the path that Tab would complete the query's last path to, for the search field to show dimmed after
  /// it. Tab also quotes the path if it has to be.
  pub fn ghost(&self) -> Option<String> {
    let term = self.term_at_cursor().filter(|term| term.span.end == self.input.len())?;
    // After a closing quote, the rest wouldn't continue what is typed.
    if self.input.text.chars().last() != term.text.chars().last() {
      return None;
    }
    // Completions match ignoring case, so the rest follows what is typed even if its case differs.
    let (completion, target) = (self.tab_completion()?, self.completion_target()?);
    let typed = completion.get(..target.len()).filter(|typed| typed.to_lowercase() == target.to_lowercase())?;
    let rest = &completion[typed.len()..];
    (!rest.is_empty()).then(|| rest.to_string())
  }

  /// Replaces the path at the cursor with `path`, quoted if it has to be, and puts the cursor after it. A folder that
  /// ends the query is left unclosed by its quote, as shells do, so that its path can still be typed and completed.
  fn complete_to(&mut self, path: &str) -> Vec<Effect> {
    let Some(term) = self.term_at_cursor() else { return Vec::new() };
    let (_, target) = split_multiplier(&term.text);
    let mut text = quote(&format!("{}{path}", &term.text[..term.text.len() - target.len()]));
    let folder = complete::split(path).is_some_and(|(_, name)| name.is_empty());
    if folder && term.span.end == self.input.len() && text.starts_with('"') {
      text.pop();
    }
    let start = self.input.byte_index(term.span.start);
    let end = self.input.byte_index(term.span.end);
    self.input.text.replace_range(start..end, &text);
    self.input.cursor = term.span.start + text.chars().count();
    self.input.selected = false;
    self.debounce = Some(Instant::now() + DEBOUNCE);
    self.refresh_completions()
  }

  /// Adds the selected image to the query, or subtracts it, and searches.
  fn search_like_selected(&mut self, add: bool) -> Vec<Effect> {
    let filepath = &self.selected_result().expect("an image is selected").filepath;
    let relative = filepath.strip_prefix(&self.root).and_then(|path| path.strip_prefix(std::path::MAIN_SEPARATOR));
    let path = quote(&relative.map_or(filepath.clone(), |path| format!(".{}{path}", std::path::MAIN_SEPARATOR)));
    let query = query::close_quote(self.input.query());
    self.input.text = match (query.is_empty(), add) {
      (true, true) => path,
      (true, false) => format!("- {path}"),
      (false, _) => format!("{query} {} {path}", if add { '+' } else { '-' }),
    };
    self.input.cursor = self.input.len();
    self.input.selected = false;
    self.debounce = None;
    self.begin_search(self.input.query().to_string(), true)
  }

  fn load_more_if_detail(&mut self) -> Vec<Effect> {
    if self.view == View::Detail { self.load_more() } else { Vec::new() }
  }

  pub fn toggle_view(&mut self) {
    self.pending_detail_advance = false;
    self.view = if self.view == View::Grid { View::Detail } else { View::Grid };
    if self.view == View::Detail {
      self.show_selected_path = !self.results.is_empty();
    } else {
      self.reveal_selection = true;
    }
  }

  fn move_by(&mut self, offset: isize) -> Vec<Effect> {
    if self.results.is_empty() {
      return Vec::new();
    }
    self.selected = self.selected.saturating_add_signed(offset).min(self.results.len() - 1);
    self.show_selected_path = true;
    self.reveal_selection = true;
    Vec::new()
  }

  pub fn move_detail(&mut self, offset: isize) -> Vec<Effect> {
    self.pending_detail_advance = false;
    if self.results.is_empty() {
      return Vec::new();
    }
    let target = self.selected as isize + offset;
    let more_available = self.loading_more || self.next_cursor.is_some() || !self.remaining.is_empty();
    if target >= self.results.len() as isize && more_available {
      self.pending_detail_advance = true;
      return self.load_more();
    }
    let index = target.clamp(0, self.results.len() as isize - 1) as usize;
    if index == self.selected {
      return Vec::new();
    }
    self.selected = index;
    self.show_selected_path = true;
    self.load_more()
  }

  /// Selects a result clicked in the grid.
  pub fn select(&mut self, index: usize) {
    if index < self.results.len() {
      self.selected = index;
      self.focus = Focus::Results;
      self.show_selected_path = true;
      self.completions = None;
    }
  }

  pub fn scroll_grid(&mut self, lines: isize, grid_lines: usize) {
    self.page_failed = false;
    let max_scroll = grid_lines.saturating_sub(self.grid.viewport_rows);
    self.scroll = self.scroll.saturating_add_signed(lines).min(max_scroll);
  }

  pub fn copied_path(&mut self, filepath: &str) {
    self.notify(file_name(filepath), "Path copied", false);
  }
}

/// Quotes `term` as the search field reads it, if it has whitespace or characters the field would read differently.
fn quote(term: &str) -> String {
  let escapes = !cfg!(windows);
  if !term.chars().any(|c| c.is_whitespace() || c == '"' || (escapes && c == '\\')) {
    return term.to_string();
  }
  let escaped = if escapes { term.replace('\\', "\\\\").replace('"', "\\\"") } else { term.to_string() };
  format!("\"{escaped}\"")
}

pub fn file_name(filepath: &str) -> &str {
  filepath.rsplit(['/', std::path::MAIN_SEPARATOR]).next().unwrap_or(filepath)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
  }

  fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
  }

  fn results(indexes: std::ops::Range<usize>, scored: bool) -> Vec<TuiResult> {
    indexes
      .map(|index| TuiResult {
        filepath: format!("/p/{index}.jpg"),
        score: scored.then_some(1.0 - index as f64 / 100.0),
      })
      .collect()
  }

  fn respond(app: &mut App, effects: Vec<Effect>, count: usize, cursor: Option<ImageCursor>) {
    let Some(Effect::Request(generation, request)) = effects.into_iter().next() else { panic!("expected a request") };
    let scored = matches!(request, Request::Search { .. });
    app.on_response(Response {
      generation,
      request,
      outcome: Ok((results(0..count, scored), cursor)),
      skipped: Vec::new(),
    });
  }

  /// Stands in for the worker: a library of `total` images that is browsed a page at a time.
  struct Library {
    total: usize,
    requests: Vec<Request>,
  }

  impl Library {
    const PAGE: usize = 25;

    fn answer(&mut self, app: &mut App, effects: Vec<Effect>) {
      for effect in effects {
        let Effect::Request(generation, request) = effect else { panic!("expected a request, got {effect:?}") };
        self.requests.push(request.clone());
        let outcome = match &request {
          Request::Search { .. } => (results(0..self.total, true), None),
          Request::Browse(after) => {
            // The fake cursor's timestamp is the index of the next image.
            let start = after.as_ref().map_or(0, |cursor| cursor.modified_at as usize);
            let end = (start + Self::PAGE).min(self.total);
            let next = ImageCursor { modified_at: end as f64, filepath: format!("/p/{}.jpg", end.saturating_sub(1)) };
            (results(start..end, false), (end < self.total).then_some(next))
          }
        };
        app.on_response(Response { generation, request, outcome: Ok(outcome), skipped: Vec::new() });
      }
    }

    /// Answers `effects` and whatever the detail view's following frames ask for, like the event loop does.
    fn settle(&mut self, app: &mut App, mut effects: Vec<Effect>) {
      loop {
        self.answer(app, effects);
        effects = app.after_frame(0);
        if effects.is_empty() {
          break;
        }
      }
    }
  }

  /// An app browsing a library of `total` images whose first page is shown.
  fn browsing(total: usize, batch_size: usize) -> (App, Library) {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), batch_size);
    let mut library = Library { total, requests: Vec::new() };
    library.answer(&mut app, effects);
    (app, library)
  }

  fn selected_path(app: &App) -> Option<&str> {
    app.selected_result().map(|result| result.filepath.as_str())
  }

  fn type_text(app: &mut App, text: &str) -> Vec<Effect> {
    text.chars().flat_map(|c| app.on_key(key(KeyCode::Char(c)))).collect()
  }

  fn cursor() -> Option<ImageCursor> {
    Some(ImageCursor { modified_at: 1.0, filepath: "/p/24.jpg".into() })
  }

  #[test]
  fn starts_by_browsing_with_the_search_focused() {
    let (app, effects) = App::new("/p".into(), "~/p".into(), 100);
    assert_eq!(effects, [Effect::Request(1, Request::Browse(None))]);
    assert_eq!(app.focus, Focus::Search);
    assert_eq!(app.status, Some("Searching…"));
  }

  #[test]
  fn typing_debounces_the_search() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 3, None);
    type_text(&mut app, "cat");
    assert_eq!(app.input.text, "cat");
    let deadline = app.next_deadline().unwrap();
    assert!(app.tick(deadline - Duration::from_millis(1)).is_empty());
    assert_eq!(app.tick(deadline), [Effect::Request(2, Request::Search { query: "cat".into(), submitted: false })]);
    // Spaces around the query don't change it, so they don't restart the search.
    type_text(&mut app, " ");
    assert_eq!(app.next_deadline(), None);
  }

  #[test]
  fn letters_are_typed_in_the_search_field_but_bound_elsewhere() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 3, None);
    type_text(&mut app, "jo");
    assert_eq!((app.view, app.input.text.as_str()), (View::Grid, "jo"));
    app.on_key(key(KeyCode::Down));
    assert_eq!(app.focus, Focus::Results);
    app.on_key(key(KeyCode::Char('l')));
    assert_eq!(app.selected, 1);
    app.on_key(key(KeyCode::Char('o')));
    assert_eq!(app.view, View::Detail);
    app.on_key(key(KeyCode::Esc));
    assert_eq!(app.view, View::Grid);
    app.on_key(key(KeyCode::Char('/')));
    assert_eq!(app.focus, Focus::Search);
  }

  #[test]
  fn moves_by_rows_and_returns_to_the_search_from_the_top_row() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 10, None);
    app.grid.columns = 4;
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Char('j')));
    assert_eq!(app.selected, 4);
    app.on_key(key(KeyCode::Up));
    assert_eq!((app.selected, app.focus), (0, Focus::Results));
    app.on_key(key(KeyCode::Up));
    assert_eq!(app.focus, Focus::Search);
  }

  #[test]
  fn ignores_stale_responses() {
    let (mut app, first) = App::new("/p".into(), "~/p".into(), 100);
    type_text(&mut app, "dog");
    let second = app.on_key(key(KeyCode::Enter));
    respond(&mut app, first, 5, None);
    assert!(app.results.is_empty());
    respond(&mut app, second, 5, None);
    assert_eq!(app.results.len(), 5);
    assert!(app.ranked);
  }

  #[test]
  fn reveals_search_results_in_batches() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 2);
    type_text(&mut app, "dog");
    let effects = app.on_key(key(KeyCode::Enter));
    respond(&mut app, effects, 5, None);
    assert_eq!(app.results.len(), 2);
    app.grid.viewport_rows = 10;
    assert!(app.after_frame(0).is_empty());
    assert_eq!(app.results.len(), 4);
    app.after_frame(0);
    app.after_frame(0);
    assert_eq!(app.results.len(), 5);
  }

  #[test]
  fn browsing_pages_with_the_cursor_and_advances_the_detail_view() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 25, cursor());
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Char('o')));
    app.selected = 24;
    let effects = app.on_key(key(KeyCode::Right));
    assert_eq!(effects, [Effect::Request(1, Request::Browse(cursor()))]);
    assert_eq!(app.status, Some("Loading…"));
    respond(&mut app, effects, 25, None);
    assert_eq!((app.results.len(), app.selected), (50, 25));
  }

  #[test]
  fn loads_the_next_page_after_advancing_into_a_new_one() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 25, cursor());
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Char('o')));
    app.filmstrip_neighbors = 24;
    app.selected = 24;
    let effects = app.on_key(key(KeyCode::Right));
    respond(&mut app, effects, 25, cursor());
    assert_eq!(app.selected, 25);
    assert_eq!(app.after_frame(0), [Effect::Request(1, Request::Browse(cursor()))]);
  }

  #[test]
  fn reports_failed_searches() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    type_text(&mut app, "./cat.jpg");
    let effects = app.on_key(key(KeyCode::Enter));
    let Some(Effect::Request(generation, request)) = effects.into_iter().next() else { panic!() };
    app.on_response(Response {
      generation,
      request,
      outcome: Err("interactive mode supports text queries only".into()),
      skipped: Vec::new(),
    });
    assert_eq!(app.notifications[0].title, "Search failed");
    assert!(app.notifications[0].error);
    assert_eq!(app.status, None);
  }

  #[test]
  fn requests_a_failed_page_again_only_after_user_input() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 25, cursor());
    let page = app.after_frame(0);
    assert_eq!(page, [Effect::Request(1, Request::Browse(cursor()))]);
    app.on_response(Response {
      generation: 1,
      request: Request::Browse(cursor()),
      outcome: Err("failed".into()),
      skipped: Vec::new(),
    });
    assert!(app.after_frame(0).is_empty());
    app.scroll_grid(1, 0);
    assert_eq!(app.after_frame(0), page);
  }

  #[test]
  fn pages_a_new_search_after_a_failed_page() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 25, cursor());
    app.after_frame(0);
    // The page fails after typing has scheduled the next search, but before that search starts.
    type_text(&mut app, "c");
    app.on_key(key(KeyCode::Backspace));
    app.on_response(Response {
      generation: 1,
      request: Request::Browse(cursor()),
      outcome: Err("failed".into()),
      skipped: Vec::new(),
    });
    let effects = app.tick(Instant::now() + DEBOUNCE);
    respond(&mut app, effects, 25, cursor());
    assert_eq!(app.after_frame(0), [Effect::Request(2, Request::Browse(cursor()))]);
  }

  #[test]
  fn shows_no_results() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 0, None);
    assert_eq!(app.status, Some("No results"));
  }

  #[test]
  fn plus_and_minus_search_like_and_unlike_the_selected_image() {
    let sep = std::path::MAIN_SEPARATOR;
    let (mut app, effects) = App::new(format!("{sep}p"), "~/p".into(), 100);
    respond(&mut app, effects, 3, None);
    app.results[0].filepath = format!("{sep}p{sep}0.jpg");
    app.results[1].filepath = format!("{sep}p{sep}my cat.jpg");
    app.results[2].filepath = format!("{sep}elsewhere{sep}2.jpg");
    // In the search field, they are typed.
    assert_eq!(app.on_key(key(KeyCode::Char('+'))), []);
    app.on_key(key(KeyCode::Backspace));
    app.on_key(key(KeyCode::Down));
    assert!(app.hotkeys().contains(&("+/-".into(), "More/less like this")));
    let press = |app: &mut App, selected: usize, c: char| {
      app.selected = selected;
      let effects = app.on_key(key(KeyCode::Char(c)));
      let [Effect::Request(_, Request::Search { query, submitted: true })] = effects.as_slice() else {
        panic!("{effects:?}")
      };
      assert_eq!((query, app.focus, app.input.cursor), (&app.input.text, Focus::Results, app.input.len()));
      query.clone()
    };
    // Paths are relative to the searched folder, quoted if they need to be, and absolute outside it.
    assert_eq!(press(&mut app, 0, '-'), format!("- .{sep}0.jpg"));
    assert_eq!(press(&mut app, 1, '+'), format!("- .{sep}0.jpg + \".{sep}my cat.jpg\""));
    assert_eq!(press(&mut app, 2, '+'), format!("- .{sep}0.jpg + \".{sep}my cat.jpg\" + {sep}elsewhere{sep}2.jpg"));
    // A quote left open, as completing a folder leaves it, is closed first, so the path is a term of its own.
    app.input.text = "\"kitty".into();
    assert_eq!(press(&mut app, 0, '+'), format!("\"kitty\" + .{sep}0.jpg"));
    assert_eq!(query::parse(&app.input.text).len(), 2);
  }

  #[test]
  fn copy_actions_need_a_selected_result_outside_the_search_field() {
    let (mut app, effects) = App::new("/p".into(), "~/p".into(), 100);
    respond(&mut app, effects, 2, None);
    assert!(app.on_key(ctrl('y')).is_empty());
    assert!(!app.hotkeys().iter().any(|(_, label)| *label == "Copy"));
    app.on_key(key(KeyCode::Down));
    assert_eq!(app.on_key(key(KeyCode::Char('p'))), [Effect::CopyPath("/p/0.jpg".into())]);
    assert_eq!(app.on_key(ctrl('s')), [Effect::Download("/p/0.jpg".into())]);
    let hotkeys = app.hotkeys();
    assert!(hotkeys.contains(&("y".into(), "Copy")));
    app.on_key(ctrl('f'));
    app.on_key(ctrl('o'));
    assert_eq!(app.on_key(ctrl('y')), [Effect::CopyImage("/p/0.jpg".into())]);
    assert!(app.hotkeys().contains(&("^Y".into(), "Copy")));
  }

  #[test]
  fn quits_on_ctrl_c_anywhere() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    assert_eq!(app.on_key(ctrl('c')), [Effect::Quit]);
  }

  #[test]
  fn edits_text_like_a_line_editor() {
    let mut input = Input::default();
    for c in "hello wide world".chars() {
      input.edit(&key(KeyCode::Char(c)));
    }
    input.edit(&ctrl('w'));
    assert_eq!(input.text, "hello wide ");
    input.edit(&key(KeyCode::Home));
    input.edit(&key(KeyCode::Delete));
    assert_eq!(input.text, "ello wide ");
    input.edit(&ctrl('e'));
    input.edit(&key(KeyCode::Backspace));
    assert_eq!(input.text, "ello wide");
    input.edit(&key(KeyCode::Left));
    input.edit(&ctrl('k'));
    assert_eq!(input.text, "ello wid");
    input.edit(&ctrl('u'));
    assert_eq!(input.text, "");
    assert_eq!(input.edit(&key(KeyCode::F(1))), None);
  }

  #[test]
  fn edits_words_and_characters_with_the_shell_s_keys() {
    let with = |code, modifiers| KeyEvent::new(code, modifiers);
    let (alt, control) = (KeyModifiers::ALT, KeyModifiers::CONTROL);
    let mut input = Input::default();
    for c in "a ./big-cat.jpg".chars() {
      input.edit(&key(KeyCode::Char(c)));
    }
    let mut expect = |event: KeyEvent, text: &str, cursor: usize| {
      input.edit(&event);
      assert_eq!((input.text.as_str(), input.cursor), (text, cursor), "{event:?}");
    };
    // Option+Backspace on macOS, which terminals send as Esc and Backspace.
    expect(with(KeyCode::Backspace, alt), "a ./big-cat.", 12);
    expect(with(KeyCode::Char('b'), alt), "a ./big-cat.", 8);
    expect(with(KeyCode::Left, control), "a ./big-cat.", 4);
    expect(with(KeyCode::Left, alt), "a ./big-cat.", 0);
    expect(with(KeyCode::Char('f'), alt), "a ./big-cat.", 1);
    expect(with(KeyCode::Right, alt), "a ./big-cat.", 7);
    expect(with(KeyCode::Char('b'), control), "a ./big-cat.", 6);
    expect(with(KeyCode::Char('f'), control), "a ./big-cat.", 7);
    expect(with(KeyCode::Char('d'), alt), "a ./big.", 7);
    expect(with(KeyCode::Char('h'), control), "a ./bi.", 6);
    expect(with(KeyCode::Char('d'), control), "a ./bi", 6);
    expect(with(KeyCode::Home, KeyModifiers::NONE), "a ./bi", 0);
    // Ctrl+Delete and Ctrl+Backspace on Windows.
    expect(with(KeyCode::Delete, control), " ./bi", 0);
    expect(with(KeyCode::End, KeyModifiers::NONE), " ./bi", 5);
    expect(with(KeyCode::Backspace, control), " ./", 3);
    expect(with(KeyCode::Backspace, alt), "", 0);
  }

  #[test]
  fn deleting_with_control_keys_replaces_the_selection() {
    for c in ['h', 'd'] {
      let mut input = Input { text: "cat".into(), cursor: 3, selected: true };
      assert_eq!(input.edit(&ctrl(c)), Some(true));
      assert_eq!((input.text.as_str(), input.cursor), ("", 0), "{c}");
    }
  }

  #[test]
  fn deletes_a_word_after_multibyte_whitespace() {
    let mut input = Input { text: "a\u{3000}b".into(), cursor: 3, selected: false };
    input.edit(&ctrl('w'));
    assert_eq!((input.text.as_str(), input.cursor), ("a\u{3000}", 2));
  }

  #[test]
  fn searches_show_ranked_results_and_no_path_until_one_is_selected() {
    let (mut app, mut library) = browsing(2, 25);
    type_text(&mut app, "cat");
    let effects = app.on_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::Request(2, Request::Search { query: "cat".into(), submitted: true })]);
    assert_eq!(app.status, Some("Searching…"));
    library.answer(&mut app, effects);
    assert_eq!((app.focus, app.ranked, app.status, app.show_selected_path), (Focus::Search, true, None, false));
    app.on_key(key(KeyCode::Down));
    assert_eq!((app.focus, app.show_selected_path, selected_path(&app)), (Focus::Results, true, Some("/p/0.jpg")));
    app.on_key(key(KeyCode::Right));
    assert_eq!(app.selected_result(), Some(&TuiResult { filepath: "/p/1.jpg".into(), score: Some(0.99) }));
  }

  #[test]
  fn submitting_searches_at_once_and_only_once() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, " cat ");
    assert_eq!(
      app.on_key(key(KeyCode::Enter)),
      [Effect::Request(2, Request::Search { query: "cat".into(), submitted: true })]
    );
    assert!(app.tick(Instant::now() + DEBOUNCE).is_empty());
    assert_eq!(app.next_deadline(), None);
  }

  #[test]
  fn searches_once_typing_pauses() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "ca");
    let first_deadline = app.next_deadline().unwrap();
    std::thread::sleep(Duration::from_millis(5));
    type_text(&mut app, "t");
    assert!(app.tick(first_deadline).is_empty());
    let deadline = app.next_deadline().unwrap();
    assert_eq!(app.tick(deadline), [Effect::Request(2, Request::Search { query: "cat".into(), submitted: false })]);
    assert!(app.tick(deadline + DEBOUNCE).is_empty());
  }

  #[test]
  fn only_changes_to_the_query_search() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "cat");
    app.tick(Instant::now() + DEBOUNCE);
    for code in [KeyCode::Left, KeyCode::Home, KeyCode::End, KeyCode::Delete] {
      app.on_key(key(code));
      assert_eq!(app.next_deadline(), None, "{code:?}");
    }
    for _ in 0..3 {
      app.on_key(key(KeyCode::Backspace));
    }
    assert_eq!(app.tick(Instant::now() + DEBOUNCE), [Effect::Request(3, Request::Browse(None))]);
  }

  #[test]
  fn searches_with_only_terms_to_subtract() {
    let (mut app, mut library) = browsing(2, 25);
    type_text(&mut app, "- fence");
    let effects = app.on_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::Request(2, Request::Search { query: "- fence".into(), submitted: true })]);
    library.answer(&mut app, effects);
    assert!(app.ranked);
  }

  #[test]
  fn a_query_without_terms_browses_page_by_page() {
    let (mut app, mut library) = browsing(26, 25);
    type_text(&mut app, "cat");
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    app.on_key(ctrl('w'));
    type_text(&mut app, "+ ");
    let effects = app.on_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::Request(3, Request::Browse(None))]);
    library.answer(&mut app, effects);
    assert_eq!((app.results.len(), app.ranked), (25, false));
    let page = app.after_frame(0);
    assert!(matches!(page[..], [Effect::Request(3, Request::Browse(Some(_)))]));
    library.answer(&mut app, page);
    assert_eq!(app.results.len(), 26);
  }

  /// Answers the search in `effects` with `count` results, leaving out `skipped`.
  fn respond_skipping(app: &mut App, effects: Vec<Effect>, count: usize, skipped: &[(&str, Skipped)]) {
    let Some(Effect::Request(generation, request)) = effects.into_iter().next() else { panic!("expected a request") };
    let skipped = skipped.iter().map(|(term, reason)| (term.to_string(), reason.clone())).collect();
    app.on_response(Response { generation, request, outcome: Ok((results(0..count, true), None)), skipped });
  }

  #[test]
  fn downloads_urls_only_for_submitted_queries() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "https://x/cat.jpg");
    let typed = Request::Search { query: "https://x/cat.jpg".into(), submitted: false };
    assert_eq!(app.tick(Instant::now() + DEBOUNCE), [Effect::Request(2, typed)]);
    let submitted = Request::Search { query: "https://x/cat.jpg".into(), submitted: true };
    assert_eq!(app.on_key(key(KeyCode::Enter)), [Effect::Request(3, submitted)]);
  }

  #[test]
  fn a_search_that_leaves_out_every_term_keeps_the_results() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "./ca - https://x/y.jpg");
    let effects = app.tick(Instant::now() + DEBOUNCE);
    respond_skipping(&mut app, effects, 0, &[("./ca", Skipped::NotFound), ("https://x/y.jpg", Skipped::NotDownloaded)]);
    assert_eq!((app.results.len(), app.ranked, app.status), (2, false, None));
    assert_eq!(app.hint().as_deref(), Some("Press Enter to search by the URL"));

    type_text(&mut app, " + cat");
    let effects = app.tick(Instant::now() + DEBOUNCE);
    respond_skipping(&mut app, effects, 1, &[("./ca", Skipped::NotFound), ("https://x/y.jpg", Skipped::NotDownloaded)]);
    assert_eq!((app.results.len(), app.ranked), (1, true));
  }

  #[test]
  fn hints_at_the_images_that_the_search_left_out() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "./a.jpg + ./b.jpg - cat");
    let effects = app.on_key(key(KeyCode::Enter));
    let failed = Skipped::Failed("File \"./b.jpg\" is not an image.".into());
    respond_skipping(&mut app, effects, 1, &[("./b.jpg", failed.clone())]);
    assert_eq!(app.hint().as_deref(), Some("File \"./b.jpg\" is not an image."));
    for (skipped, hint) in [
      (vec![("./a.jpg", Skipped::NotFound)], "Image not found"),
      (vec![("./a.jpg", Skipped::NotFound), ("./b.jpg", Skipped::NotFound)], "2 images not found"),
      (vec![("./a.jpg", Skipped::NotFound), ("./b.jpg", failed.clone())], "2 images ignored"),
    ] {
      let effects = app.on_key(key(KeyCode::Enter));
      respond_skipping(&mut app, effects, 1, &skipped);
      assert_eq!(app.hint().as_deref(), Some(hint));
    }
    // Only the terms still in the query count.
    app.on_key(ctrl('u'));
    type_text(&mut app, "./a.jpg");
    assert_eq!(app.hint().as_deref(), Some("Image not found"));
    app.on_key(key(KeyCode::Backspace));
    assert_eq!(app.hint(), None);
  }

  fn paths(paths: &[&str]) -> Vec<String> {
    paths.iter().map(|path| path.to_string()).collect()
  }

  /// Answers the listing that `effects` asked for with `names`.
  fn list(app: &mut App, effects: Vec<Effect>, names: &[&str]) -> Vec<Effect> {
    let [Effect::List(folder)] = &effects[..] else { panic!("lists nothing: {effects:?}") };
    app.listed(folder.clone(), paths(names))
  }

  fn shown(app: &App) -> Option<(Vec<&str>, Option<usize>)> {
    let completions = app.completions.as_ref()?;
    Some((completions.paths.iter().map(String::as_str).collect(), completions.selected))
  }

  #[test]
  fn shows_the_rest_of_a_completion_whose_case_differs_from_what_is_typed() {
    let (mut app, _) = browsing(2, 25);
    let effects = type_text(&mut app, "./my");
    list(&mut app, effects, &["My Photos/"]);
    assert_eq!(app.ghost(), Some(" Photos/".into()));
  }

  #[test]
  fn completes_paths_as_they_are_typed() {
    let (mut app, _) = browsing(2, 25);
    assert_eq!(type_text(&mut app, "kitty + 2:."), []);
    let effects = type_text(&mut app, "/");
    assert_eq!(effects, [Effect::List("./".into())]);
    assert_eq!(list(&mut app, effects, &["cat.jpg", "cats/", "dog.png"]), []);
    assert_eq!(shown(&app), Some((vec!["./cat.jpg", "./cats/", "./dog.png"], None)));
    assert_eq!(app.hotkeys()[..2], [("Up/Down".into(), "Select path"), ("Esc".into(), "Close")]);
    // Typing filters what the folder holds without listing it again, and the rest of the first path is shown dimmed.
    assert_eq!(type_text(&mut app, "c"), []);
    assert_eq!((shown(&app), app.ghost()), (Some((vec!["./cat.jpg", "./cats/"], None)), Some("at.jpg".into())));
    let mut select = |code: KeyCode| {
      assert_eq!(app.on_key(key(code)), [], "{code:?}");
      (shown(&app).and_then(|(_, selected)| selected), app.ghost())
    };
    assert_eq!(select(KeyCode::Down), (Some(0), Some("at.jpg".into())));
    assert_eq!(select(KeyCode::Down), (Some(1), Some("ats/".into())));
    assert_eq!(select(KeyCode::Down), (Some(1), Some("ats/".into())));
    assert_eq!(select(KeyCode::Up), (Some(0), Some("at.jpg".into())));
    assert_eq!(select(KeyCode::Up), (None, Some("at.jpg".into())));
    // Tab completes to the first path, or the selected one.
    app.debounce = None;
    assert_eq!(app.on_key(key(KeyCode::Tab)), []);
    assert_eq!((app.input.text.as_str(), shown(&app), app.debounce.is_some()), ("kitty + 2:./cat.jpg", None, true));
    for _ in 0..".jpg".len() {
      app.on_key(key(KeyCode::Backspace));
    }
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Down));
    let listing = app.on_key(key(KeyCode::Enter));
    assert_eq!(listing, [Effect::List("./cats/".into())]);
    assert_eq!((app.input.text.as_str(), app.focus), ("kitty + 2:./cats/", Focus::Search));
    // Text ends the completions, and a path in the middle of the query completes without being shown dimmed.
    assert_eq!(type_text(&mut app, " - dog"), []);
    let effects: Vec<Effect> = (0.." - dog".len()).flat_map(|_| app.on_key(key(KeyCode::Left))).collect();
    assert_eq!(effects, [], "the folder is still being listed");
    list(&mut app, listing, &["a.jpg", "b.jpg"]);
    assert_eq!((shown(&app).map(|(paths, _)| paths.len()), app.ghost()), (Some(2), None));
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.input.text, "kitty + 2:./cats/a.jpg - dog");
  }

  #[test]
  fn enter_searches_unless_a_completion_is_selected_and_esc_closes_them() {
    let (mut app, _) = browsing(2, 25);
    let effects = type_text(&mut app, "./");
    list(&mut app, effects, &["cat.jpg", "dog.png"]);
    let effects = app.on_key(key(KeyCode::Enter));
    assert!(matches!(effects[..], [Effect::Request(_, Request::Search { submitted: true, .. })]), "{effects:?}");
    assert_eq!(shown(&app), None);
    type_text(&mut app, "c");
    app.on_key(key(KeyCode::Backspace));
    assert!(shown(&app).is_some());
    app.on_key(key(KeyCode::Esc));
    assert_eq!((shown(&app), app.focus), (None, Focus::Search));
    // Tab still completes.
    app.on_key(key(KeyCode::Tab));
    assert_eq!((app.input.text.as_str(), shown(&app)), ("./cat.jpg", None));
    app.on_key(key(KeyCode::Esc));
    assert_eq!(app.focus, Focus::Results);
  }

  #[test]
  fn lists_each_folder_once_and_drops_listings_of_folders_the_path_left() {
    let (mut app, _) = browsing(2, 25);
    let listing_here = type_text(&mut app, "./a");
    let listing_a = type_text(&mut app, "/");
    assert_eq!(listing_a, [Effect::List("./a/".into())]);
    assert_eq!(list(&mut app, listing_here, &["a/", "b.jpg"]), []);
    assert_eq!(shown(&app), None);
    // While a folder is being listed, typing in it doesn't list it again.
    assert_eq!(type_text(&mut app, "x"), []);
    list(&mut app, listing_a, &["x.jpg", "xs/"]);
    assert_eq!(shown(&app), Some((vec!["./a/x.jpg", "./a/xs/"], None)));
    // Only the latest folder is kept.
    app.on_key(key(KeyCode::Backspace));
    let effects = app.on_key(key(KeyCode::Backspace));
    assert_eq!(effects, [Effect::List("./".into())]);
    list(&mut app, effects, &["a/"]);
    // Leaving the path drops its folder's listing too, so that coming back lists it again.
    app.on_key(ctrl('u'));
    assert_eq!(type_text(&mut app, "./"), [Effect::List("./".into())]);
  }

  #[test]
  fn completed_paths_are_quoted_when_they_need_to_be() {
    let (mut app, _) = browsing(2, 25);
    let effects = type_text(&mut app, "cat - ./My");
    list(&mut app, effects, &["My Photos/"]);
    assert_eq!(app.ghost().as_deref(), Some(" Photos/"));
    // A folder that ends the query is left in an open quote, so that its rest is still shown and completed.
    let effects = app.on_key(key(KeyCode::Tab));
    assert_eq!(app.input.text, "cat - \"./My Photos/");
    assert_eq!(effects, [Effect::List("./My Photos/".into())]);
    list(&mut app, effects, &["Cats/", "dog.jpg"]);
    assert_eq!(app.ghost().as_deref(), Some("Cats/"));
    let effects = type_text(&mut app, "d");
    assert_eq!((effects, app.ghost().as_deref()), (vec![], Some("og.jpg")));
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.input.text, "cat - \"./My Photos/dog.jpg\"");
    // After a closing quote, the rest of the path isn't shown.
    app.on_key(key(KeyCode::Backspace));
    app.on_key(key(KeyCode::Backspace));
    assert_eq!((app.input.text.as_str(), app.ghost().as_deref()), ("cat - \"./My Photos/dog.jp", Some("g")));
    type_text(&mut app, "\"");
    assert_eq!(app.ghost(), None);
    // A folder followed by more of the query is closed.
    app.on_key(ctrl('u'));
    let effects = type_text(&mut app, "./My - dog");
    for _ in 0.." - dog".len() {
      app.on_key(key(KeyCode::Left));
    }
    list(&mut app, effects, &["My Photos/"]);
    app.on_key(key(KeyCode::Tab));
    assert_eq!(app.input.text, "\"./My Photos/\" - dog");
    // Windows doesn't allow quotes in names.
    if !cfg!(windows) {
      app.on_key(ctrl('e'));
      let mut effects = type_text(&mut app, " + ./My Photos/");
      assert_eq!(effects.remove(0), Effect::List("./".into()));
      list(&mut app, effects, &["a \"b\".jpg"]);
      app.on_key(key(KeyCode::Tab));
      assert_eq!(app.input.text, "\"./My Photos/\" - dog + \"./My Photos/a \\\"b\\\".jpg\"");
      assert_eq!(query::parse(&app.input.text)[2].text, "./My Photos/a \"b\".jpg");
    }
  }

  #[test]
  fn ignores_results_for_a_query_that_was_edited_since() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "cat");
    let effects = app.on_key(key(KeyCode::Enter));
    type_text(&mut app, "s");
    respond(&mut app, effects, 5, None);
    assert_eq!((app.results.len(), app.ranked), (2, false));
  }

  #[test]
  fn moving_stops_at_the_first_and_last_result() {
    let (mut app, _) = browsing(6, 25);
    app.grid.columns = 4;
    app.on_key(key(KeyCode::Down));
    for (code, selected) in [
      (KeyCode::Left, 0),
      (KeyCode::Char('k'), 0),
      (KeyCode::Right, 1),
      (KeyCode::Right, 2),
      (KeyCode::Left, 1),
      (KeyCode::Char('h'), 0),
      (KeyCode::Char('j'), 4),
      (KeyCode::Char('l'), 5),
      (KeyCode::Right, 5),
      (KeyCode::Down, 5),
      (KeyCode::Char('k'), 1),
    ] {
      app.on_key(key(code));
      assert_eq!((app.selected, app.focus), (selected, Focus::Results), "{code:?}");
    }
  }

  #[test]
  fn opens_the_selected_result_in_the_detail_view_and_browses_it() {
    let (mut app, _) = browsing(3, 25);
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Right));
    app.on_key(key(KeyCode::Enter));
    assert_eq!((app.view, app.focus, app.selected), (View::Detail, Focus::Results, 1));
    for (code, selected) in [
      (KeyCode::Left, 0),
      (KeyCode::Left, 0),
      (KeyCode::Char('l'), 1),
      (KeyCode::Right, 2),
      (KeyCode::Right, 2),
      (KeyCode::Char('h'), 1),
      // The detail view has no rows to move between, and Enter does not leave it.
      (KeyCode::Down, 1),
      (KeyCode::Char('j'), 1),
      (KeyCode::Char('k'), 1),
      (KeyCode::Enter, 1),
    ] {
      app.on_key(key(code));
      assert_eq!((app.view, app.selected), (View::Detail, selected), "{code:?}");
    }
    app.on_key(key(KeyCode::Char('o')));
    assert_eq!((app.view, app.focus, app.selected, app.show_selected_path), (View::Grid, Focus::Results, 1, true));
    assert!(app.reveal_selection);
  }

  #[test]
  fn chords_act_on_the_shown_selection_while_letters_stay_text_in_the_search_field() {
    let (mut app, mut library) = browsing(2, 25);
    type_text(&mut app, "cat");
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Right));
    assert_eq!(app.on_key(ctrl('y')), [Effect::CopyImage("/p/1.jpg".into())]);
    assert_eq!(app.on_key(ctrl('p')), [Effect::CopyPath("/p/1.jpg".into())]);
    assert_eq!(app.on_key(ctrl('s')), [Effect::Download("/p/1.jpg".into())]);

    // Switching views from the search field keeps it focused and its cursor in place.
    app.on_key(ctrl('f'));
    app.on_key(key(KeyCode::Home));
    app.on_key(key(KeyCode::Right));
    app.on_key(ctrl('o'));
    assert_eq!((app.view, app.focus, app.input.cursor), (View::Detail, Focus::Search, 1));
    assert_eq!(app.on_key(ctrl('p')), [Effect::CopyPath("/p/1.jpg".into())]);
    for c in "oypsq".chars() {
      assert!(app.on_key(key(KeyCode::Char(c))).is_empty(), "{c}");
    }
    assert_eq!((app.input.text.as_str(), app.view), ("coypsqat", View::Detail));

    // Back in the grid, the focused search field means no result is selected, so the chords do nothing.
    app.on_key(ctrl('o'));
    assert_eq!((app.view, app.focus), (View::Grid, Focus::Search));
    for c in ['y', 'p', 's'] {
      assert!(app.on_key(ctrl(c)).is_empty(), "{c}");
    }
  }

  #[test]
  fn focusing_the_search_field_from_the_keyboard_selects_the_query_so_that_typing_replaces_it() {
    let (mut app, _) = browsing(2, 25);
    type_text(&mut app, "cat");
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Char('/')));
    type_text(&mut app, "dog");
    assert_eq!(app.input.text, "dog");

    app.on_key(key(KeyCode::Esc));
    app.on_key(ctrl('f'));
    app.on_key(key(KeyCode::Backspace));
    assert_eq!((app.input.text.as_str(), app.input.cursor), ("", 0));

    // Any other key keeps the query and edits it as usual.
    type_text(&mut app, "cat");
    app.on_key(key(KeyCode::Esc));
    app.on_key(key(KeyCode::Up));
    assert_eq!(app.focus, Focus::Search);
    app.on_key(key(KeyCode::Left));
    type_text(&mut app, "r");
    assert_eq!(app.input.text, "cart");
  }

  #[test]
  fn escape_leaves_the_search_field_and_the_detail_view_but_never_quits() {
    let (mut app, _) = browsing(2, 25);
    app.on_key(key(KeyCode::Esc));
    assert_eq!((app.view, app.focus), (View::Grid, Focus::Results));
    app.on_key(key(KeyCode::Enter));
    assert_eq!(app.view, View::Detail);
    app.on_key(key(KeyCode::Esc));
    for ignored in [key(KeyCode::Esc), key(KeyCode::Char('q')), ctrl('q')] {
      assert!(app.on_key(ignored).is_empty());
      assert_eq!((app.view, app.focus), (View::Grid, Focus::Results));
    }
    app.on_key(ctrl('f'));
    assert_eq!(app.focus, Focus::Search);
    assert_eq!(app.on_key(ctrl('c')), [Effect::Quit]);
  }

  #[test]
  fn a_new_search_keeps_the_detail_view_open_on_its_first_result() {
    let (mut app, mut library) = browsing(3, 25);
    for code in [KeyCode::Down, KeyCode::Right, KeyCode::Char('o')] {
      app.on_key(key(code));
    }
    assert_eq!((app.view, selected_path(&app), app.show_selected_path), (View::Detail, Some("/p/1.jpg"), true));
    app.on_key(key(KeyCode::Char('/')));
    type_text(&mut app, "o");
    assert_eq!((app.input.text.as_str(), app.view, app.focus), ("o", View::Detail, Focus::Search));
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    assert_eq!((app.view, app.focus, app.selected, app.ranked), (View::Detail, Focus::Search, 0, true));
    assert!(app.show_selected_path);

    app.on_key(key(KeyCode::Esc));
    app.on_key(key(KeyCode::Right));
    assert_eq!((app.focus, app.selected), (Focus::Results, 1));
    app.on_key(key(KeyCode::Char('o')));
    assert_eq!((app.view, app.focus, app.selected, app.input.text.as_str()), (View::Grid, Focus::Results, 1, "o"));
    app.on_key(key(KeyCode::Char('o')));
    app.on_key(key(KeyCode::Up));
    assert_eq!((app.view, app.focus), (View::Detail, Focus::Search));
  }

  #[test]
  fn the_detail_view_stays_open_without_results() {
    let (mut app, mut library) = browsing(3, 25);
    for code in [KeyCode::Down, KeyCode::Char('o'), KeyCode::Char('/'), KeyCode::Char('x')] {
      app.on_key(key(code));
    }
    library.total = 0;
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    assert_eq!((app.view, app.status, app.selected_result()), (View::Detail, Some("No results"), None));
    assert!(app.on_key(ctrl('y')).is_empty());
    for code in [KeyCode::Down, KeyCode::Right, KeyCode::Left, KeyCode::Char('o'), KeyCode::Char('o')] {
      assert!(app.on_key(key(code)).is_empty(), "{code:?}");
    }
    assert_eq!((app.view, app.focus), (View::Detail, Focus::Results));

    library.total = 1;
    app.on_key(key(KeyCode::Char('/')));
    app.on_key(key(KeyCode::Backspace));
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    assert_eq!((app.view, selected_path(&app), app.ranked, app.status), (View::Detail, Some("/p/0.jpg"), false, None));
  }

  #[test]
  fn results_arriving_in_the_detail_view_replace_the_shown_image() {
    for (count, score) in [(0, None), (1, Some(1.0))] {
      let (mut app, mut library) = browsing(3, 25);
      type_text(&mut app, "cat");
      let effects = app.on_key(key(KeyCode::Enter));
      for code in [KeyCode::Down, KeyCode::Right, KeyCode::Char('o')] {
        app.on_key(key(code));
      }
      assert_eq!((app.view, selected_path(&app)), (View::Detail, Some("/p/1.jpg")));
      library.total = count;
      library.answer(&mut app, effects);
      assert_eq!((app.view, app.results.len(), app.selected), (View::Detail, count, 0));
      assert_eq!(app.selected_result().and_then(|result| result.score), score);
    }
  }

  #[test]
  fn browsing_the_detail_view_to_the_end_loads_every_result() {
    for (query, neighbors) in [("", 0), ("", 2), ("cat", 0), ("cat", 2)] {
      let (mut app, mut library) = browsing(51, 25);
      if !query.is_empty() {
        type_text(&mut app, query);
        let effects = app.on_key(key(KeyCode::Enter));
        library.answer(&mut app, effects);
      }
      assert_eq!(app.results.len(), 25);
      app.on_key(key(KeyCode::Down));
      app.filmstrip_neighbors = neighbors;
      let effects = app.on_key(key(KeyCode::Char('o')));
      library.settle(&mut app, effects);
      for index in 1..51 {
        let effects = app.on_key(key(KeyCode::Right));
        library.settle(&mut app, effects);
        assert_eq!(app.selected, index, "{query:?} with {neighbors} neighbors");
        // The results shown next to the selection in the filmstrip are loaded ahead of it.
        assert!(app.results.len() > (index + neighbors).min(50), "{query:?} with {neighbors} neighbors at {index}");
      }
      app.on_key(key(KeyCode::Right));
      assert_eq!(app.selected, 50);
      app.on_key(key(KeyCode::Left));
      app.on_key(key(KeyCode::Char('o')));
      assert_eq!((app.view, app.selected, app.results.len()), (View::Grid, 49, 51));
      let browses = library.requests.iter().filter(|request| matches!(request, Request::Browse(_))).count();
      let searches = library.requests.len() - browses;
      assert_eq!((browses, searches), if query.is_empty() { (3, 0) } else { (1, 1) });
    }
  }

  #[test]
  fn an_advance_past_the_loaded_results_waits_for_the_next_page_unless_cancelled() {
    for (action, view, selected) in
      [(KeyCode::Left, View::Detail, 23), (KeyCode::Right, View::Detail, 25), (KeyCode::Char('o'), View::Grid, 24)]
    {
      let (mut app, mut library) = browsing(26, 25);
      app.on_key(key(KeyCode::Down));
      app.on_key(key(KeyCode::Char('o')));
      // The next page starts loading at the last loaded result and has not arrived yet.
      let mut page = Vec::new();
      for _ in 0..25 {
        page.extend(app.on_key(key(KeyCode::Right)));
      }
      assert_eq!((app.selected, page.len()), (24, 1));
      assert!(app.on_key(key(KeyCode::Right)).is_empty());
      assert!(app.on_key(key(action)).is_empty());
      library.answer(&mut app, page);
      assert_eq!((app.view, app.selected, app.results.len()), (view, selected, 26), "{action:?}");
      assert_eq!(library.requests.len(), 2);
    }
  }

  #[test]
  fn a_new_search_discards_the_page_being_loaded() {
    let (mut app, mut library) = browsing(26, 25);
    let page = app.after_frame(0);
    assert!(matches!(page[..], [Effect::Request(1, Request::Browse(Some(_)))]));
    assert_eq!(app.status, Some("Loading…"));
    type_text(&mut app, "cat");
    let search = app.tick(Instant::now() + DEBOUNCE);
    assert_eq!(search, [Effect::Request(2, Request::Search { query: "cat".into(), submitted: false })]);
    library.answer(&mut app, page);
    assert_eq!((app.results.len(), app.ranked), (25, false));
    library.answer(&mut app, search);
    assert_eq!((app.results.len(), app.ranked, app.status), (25, true, None));
  }

  #[test]
  fn showing_more_results_keeps_the_selection() {
    let (mut app, mut library) = browsing(3, 2);
    // Browsed pages are shown whole, whatever the search batch size is.
    assert_eq!(app.results.len(), 3);
    type_text(&mut app, "cat");
    let effects = app.on_key(key(KeyCode::Enter));
    library.answer(&mut app, effects);
    app.on_key(key(KeyCode::Down));
    app.on_key(key(KeyCode::Right));
    assert_eq!(app.results.len(), 2);
    assert!(app.after_frame(0).is_empty());
    assert_eq!((app.results.len(), app.selected, app.focus, app.show_selected_path), (3, 1, Focus::Results, true));
  }

  #[test]
  fn a_page_that_failed_to_load_is_requested_again() {
    for detail in [false, true] {
      let (mut app, mut library) = browsing(26, 25);
      if detail {
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Char('o')));
        app.selected = 23;
      }
      let page = if detail { app.on_key(key(KeyCode::Right)) } else { app.after_frame(0) };
      let Some(Effect::Request(generation, request)) = page.into_iter().next() else { panic!("expected a request") };
      app.on_response(Response {
        generation,
        request: request.clone(),
        outcome: Err("page failed".into()),
        skipped: Vec::new(),
      });
      let notification = &app.notifications[0];
      assert_eq!(
        (notification.title.as_str(), notification.message.as_str()),
        ("Unable to load more images", "page failed")
      );
      assert!(notification.error);
      assert_eq!((app.results.len(), app.status), (25, None));

      let retry = if detail {
        app.on_key(key(KeyCode::Right))
      } else {
        app.scroll_grid(1, 0);
        app.after_frame(0)
      };
      assert_eq!(retry, [Effect::Request(generation, request)]);
      library.answer(&mut app, retry);
      assert_eq!((app.results.len(), app.notifications.len()), (26, 1));
      if detail {
        assert_eq!((app.view, app.selected), (View::Detail, 25));
      }
    }
  }

  #[test]
  fn notifications_name_the_copied_file_and_expire() {
    let (mut app, _) = browsing(1, 25);
    app.copied_path(&["", "photos", "cat.jpg"].join(std::path::MAIN_SEPARATOR_STR));
    let notification = &app.notifications[0];
    assert_eq!((notification.title.as_str(), notification.message.as_str()), ("cat.jpg", "Path copied"));
    assert!(!notification.error);
    let expires = app.next_deadline().unwrap();
    app.tick(expires - Duration::from_millis(1));
    assert_eq!(app.notifications.len(), 1);
    app.tick(expires);
    assert!(app.notifications.is_empty());
    assert_eq!(app.next_deadline(), None);
  }

  #[test]
  fn clicking_a_card_selects_it() {
    let (mut app, _) = browsing(3, 25);
    app.select(2);
    assert_eq!((app.selected, app.focus, app.show_selected_path), (2, Focus::Results, true));
    app.select(3);
    assert_eq!(app.selected, 2);
  }

  #[test]
  fn scrolling_stops_at_the_ends_of_the_grid() {
    let (mut app, _) = browsing(3, 25);
    app.grid.viewport_rows = 10;
    for (lines, scroll) in [(-3, 0), (3, 3), (100, 20), (-100, 0)] {
      app.scroll_grid(lines, 30);
      assert_eq!(app.scroll, scroll);
    }
  }
}
