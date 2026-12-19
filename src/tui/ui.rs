use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget, Wrap};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::app::{App, Focus, View, file_name};
use super::images::{Fit, ImageKey, ImageState, Images, Variant};
use super::worker::Skipped;
use super::{complete, query};
use crate::kitty;
use crate::model::is_text_query;

const CARD_MIN_WIDTH: u16 = 24;
const CARD_HEIGHT: u16 = 16;
const GUTTER: u16 = 1;
const THUMBNAIL_ROWS: u16 = 13;
const FILMSTRIP_HEIGHT: u16 = 9;
const FILMSTRIP_SLOT_WIDTH: u16 = 16;

const ACCENT: Color = Color::Blue;
const BLURRED: Color = Color::DarkGray;
/// The path completions' widest, borders included.
const COMPLETIONS_MAX_WIDTH: u16 = 40;

fn muted() -> Style {
  Style::default().add_modifier(Modifier::DIM)
}

/// Where things were drawn, for mapping mouse clicks back to them.
#[derive(Default)]
pub struct HitMap {
  pub input: Rect,
  pub grid: Rect,
  pub cards: Vec<(Rect, usize)>,
  pub detail_image: Rect,
  pub filmstrip: Vec<(Rect, isize)>,
  /// The completions shown over the results, which clicks do not reach through.
  pub completions: Rect,
  /// The grid's full height in lines, for scrolling.
  pub grid_lines: usize,
}

pub struct Context<'a> {
  pub images: &'a mut Images,
  pub cell_pixels: (u16, u16),
}

pub fn draw(frame: &mut Frame<'_>, app: &mut App, context: &mut Context<'_>) -> HitMap {
  let area = frame.area();
  let mut hits = HitMap::default();
  if area.height < 8 || area.width < 10 {
    return hits;
  }
  let input = Rect::new(area.x + 1, area.y + 1, area.width - 2, 3);
  let footer_height = 2;
  let main = Rect::new(area.x, area.y + 4, area.width, area.height - 4 - footer_height);
  let path_line = Rect::new(area.x + 1, main.bottom(), area.width - 2, 1);
  let hotkeys = Rect::new(area.x + 1, main.bottom() + 1, area.width - 2, 1);

  hits.input = input;
  let term_x = draw_input(frame, app, input);
  match app.view {
    View::Grid => draw_grid(frame.buffer_mut(), app, context, main, &mut hits),
    View::Detail => draw_detail(frame.buffer_mut(), app, context, main, &mut hits),
  }
  draw_footer(frame.buffer_mut(), app, path_line, hotkeys);
  hits.completions = draw_completions(
    frame.buffer_mut(),
    app,
    Rect::new(input.x, input.bottom() - 1, input.width, main.height + 1),
    term_x,
  );
  draw_notifications(frame.buffer_mut(), app, Rect::new(area.x, area.y, area.width, main.bottom()));
  hits
}

fn border(focused: bool) -> (BorderType, Style) {
  if focused {
    (BorderType::Thick, Style::default().fg(ACCENT))
  } else {
    (BorderType::Plain, Style::default().fg(BLURRED))
  }
}

/// Returns where the term at the cursor starts on the screen, or the field's text if it starts before what is shown.
fn draw_input(frame: &mut Frame<'_>, app: &App, area: Rect) -> u16 {
  let focused = app.focus == Focus::Search;
  let (border_type, border_style) = border(focused);
  let order = if app.ranked { "Search results · Most similar first" } else { "All images · Recently modified first" };
  // Each title is padded with a space on both sides and stays clear of the corners.
  let title = |text: &str, width: usize| {
    Line::styled(format!(" {} ", ellipsize(text, width.saturating_sub(4))), Style::default().fg(Color::Reset))
  };
  let width = usize::from(area.width);
  let status = app.status.map(String::from).into_iter().chain(app.hint()).collect::<Vec<_>>().join(" · ");
  let status = (!status.is_empty()).then_some(status);
  let status_width = status.as_ref().map_or(0, |status| status.width().min(width / 2) + 2);
  let mut block = Block::default()
    .borders(Borders::ALL)
    .border_type(border_type)
    .border_style(border_style)
    .title_top(title(order, width.saturating_sub(status_width)).right_aligned())
    .title_bottom(title(&format!("{} · Including subfolders", app.directory), width));
  if let Some(status) = &status {
    block = block.title_top(title(status, width / 2 + 4));
  }
  let inner = block.inner(area);
  block.render(area, frame.buffer_mut());
  let width = usize::from(inner.width.saturating_sub(1)).max(1);
  // Scroll horizontally to keep the cursor visible, measuring grapheme clusters in terminal columns, as wide
  // characters and sequences such as 👩‍💻 take two.
  let chars: Vec<char> = app.input.text.chars().collect();
  let before_cursor: String = chars[..app.input.cursor].iter().collect();
  let (mut start, mut column) = (app.input.cursor, 0);
  for grapheme in before_cursor.graphemes(true).rev() {
    let grapheme_width = Span::raw(grapheme).width();
    if column + grapheme_width > width {
      break;
    }
    column += grapheme_width;
    start -= grapheme.chars().count();
  }
  if chars.is_empty() {
    Paragraph::new("Search images…").style(muted()).render(inner, frame.buffer_mut());
  } else {
    let style = if focused && app.input.selected { Style::default().reversed() } else { Style::default() };
    let mut styles = vec![Style::default(); chars.len()];
    for term in query::parse(&app.input.text) {
      let term_style = term_style(app, &term.text);
      styles[term.span].fill(term_style);
    }
    let mut spans: Vec<Span> = Vec::new();
    for (&c, &char_style) in chars[start..].iter().zip(&styles[start..]) {
      match spans.last_mut() {
        Some(span) if span.style == char_style => span.content.to_mut().push(c),
        _ => spans.push(Span::styled(c.to_string(), char_style)),
      }
    }
    if let Some(ghost) = app.ghost().filter(|_| focused && !app.input.selected) {
      spans.push(Span::styled(ghost, muted()));
    }
    Paragraph::new(Line::from(spans)).style(style).render(inner, frame.buffer_mut());
  }
  if focused {
    frame.set_cursor_position((inner.x + column as u16, inner.y));
  }
  let term_start = query::parse(&app.input.text)
    .into_iter()
    .find(|term| term.span.start <= app.input.cursor && app.input.cursor <= term.span.end)
    .map_or(start, |term| term.span.start.max(start));
  let shown_before: String = chars[start..term_start.max(start)].iter().collect();
  inner.x + u16::try_from(shown_before.width()).unwrap_or(u16::MAX).min(inner.width)
}

/// Shows the paths that the search field's path completes to by their names, keeping the selected one in view, in
/// `area`, which starts at the field's bottom border, so that their top border joins it. They start at `x`, or as far
/// left of it as they need to fit. Returns where they were drawn.
fn draw_completions(buffer: &mut Buffer, app: &App, area: Rect, x: u16) -> Rect {
  let Some(completions) = app.completions.as_ref().filter(|_| app.focus == Focus::Search) else {
    return Rect::default();
  };
  // Between the field's border and their own bottom border, as many as fit, up to eight.
  let rows = usize::from(area.height.saturating_sub(2)).min(8);
  if rows == 0 {
    return Rect::default();
  }
  let names: Vec<&str> = completions
    .paths
    .iter()
    .map(|path| {
      let (folder, _) = complete::split(path.trim_end_matches(complete::SEPARATORS)).unwrap_or_default();
      &path[folder.len()..]
    })
    .collect();
  let first = completions.selected.map_or(0, |selected| (selected + 1).saturating_sub(rows));
  // Long names are cut in the middle, keeping the end that tells similar ones apart.
  let name_width = usize::from(COMPLETIONS_MAX_WIDTH.min(area.width).saturating_sub(4));
  let shown: Vec<String> =
    names[first..names.len().min(first + rows)].iter().map(|name| ellipsize_middle(name, name_width)).collect();
  let width = u16::try_from(shown.iter().map(|name| name.width()).max().unwrap_or(0) + 4).unwrap_or(u16::MAX);
  let dropdown = Rect::new(x.min(area.right() - width), area.y, width, shown.len() as u16 + 2);
  Clear.render(dropdown, buffer);
  let (border_type, border_style) = border(true);
  let lines = shown.iter().enumerate().map(|(index, name)| {
    let selected = completions.selected == Some(first + index);
    Line::styled(format!(" {name} "), if selected { Style::default().reversed() } else { Style::default() })
  });
  Paragraph::new(lines.collect::<Vec<_>>())
    .block(Block::default().borders(Borders::ALL).border_type(border_type).border_style(border_style))
    .render(dropdown, buffer);
  // Their sides branch off the field's border, or continue its sides where they meet them.
  let (left, right) = (dropdown.x, dropdown.right() - 1);
  buffer[(left, dropdown.y)].set_symbol(if left == area.x { "┣" } else { "┳" });
  buffer[(right, dropdown.y)].set_symbol(if right == area.right() - 1 { "┫" } else { "┳" });
  let track = Rect::new(right, dropdown.y + 1, 1, shown.len() as u16);
  draw_scrollbar(buffer, track, first, names.len(), shown.len());
  dropdown
}

/// Underlines the paths and URLs in the query, in red those that the search left out, and dimmed a URL that it
/// downloads once the query is submitted.
fn term_style(app: &App, term: &str) -> Style {
  if is_text_query(term) {
    return Style::default();
  }
  let style = Style::default().underlined();
  match app.skipped.iter().find(|(skipped, _)| skipped == term).map(|(_, reason)| reason) {
    None => style,
    Some(Skipped::NotDownloaded) => style.add_modifier(Modifier::DIM),
    Some(Skipped::NotFound | Skipped::Failed(_)) => style.fg(Color::Red),
  }
}

/// Shortens `text` to `width` terminal columns, ending it with `…` if it had to be cut.
fn ellipsize(text: &str, width: usize) -> String {
  if text.width() <= width {
    return text.to_string();
  }
  if width == 0 {
    return String::new();
  }
  let mut shortened = String::new();
  let mut used = 1;
  for grapheme in text.graphemes(true) {
    used += grapheme.width();
    if used > width {
      break;
    }
    shortened.push_str(grapheme);
  }
  shortened.push('…');
  shortened
}

/// Shortens `text` to `width` terminal columns by replacing its middle with `…`, if it had to be cut.
fn ellipsize_middle(text: &str, width: usize) -> String {
  if text.width() <= width {
    return text.to_string();
  }
  let mut tail = Vec::new();
  let mut used = 0;
  for grapheme in text.graphemes(true).rev() {
    used += grapheme.width();
    if used > width.saturating_sub(1) / 2 {
      break;
    }
    tail.push(grapheme);
  }
  tail.reverse();
  let tail = tail.concat();
  ellipsize(text, width - tail.width()) + &tail
}

/// Column widths of a grid that fits as many columns of at least the minimum width as possible.
fn grid_columns(width: u16) -> Vec<u16> {
  let count = ((width + GUTTER) / (CARD_MIN_WIDTH + GUTTER)).max(1);
  let available = width.saturating_sub((count - 1) * GUTTER);
  (0..count).map(|index| available / count + u16::from(index < available % count)).collect()
}

fn draw_grid(buffer: &mut Buffer, app: &mut App, context: &mut Context<'_>, area: Rect, hits: &mut HitMap) {
  let grid = Rect::new(area.x + 1, area.y, area.width.saturating_sub(3), area.height);
  hits.grid = grid;
  let widths = grid_columns(grid.width);
  let columns = widths.len();
  let rows = app.results.len().div_ceil(columns);
  let lines = (rows * usize::from(CARD_HEIGHT + GUTTER)).saturating_sub(usize::from(GUTTER));
  let viewport = usize::from(grid.height);
  app.grid.columns = columns;
  app.grid.viewport_rows = viewport;
  hits.grid_lines = lines;

  if app.reveal_selection && !app.results.is_empty() {
    app.reveal_selection = false;
    let top = app.selected / columns * usize::from(CARD_HEIGHT + GUTTER);
    let bottom = top + usize::from(CARD_HEIGHT);
    if top < app.scroll {
      app.scroll = top;
    } else if bottom > app.scroll + viewport {
      app.scroll = bottom.saturating_sub(viewport);
    }
  }
  app.scroll = app.scroll.min(lines.saturating_sub(viewport));

  let first_row = app.scroll / usize::from(CARD_HEIGHT + GUTTER);
  for row in first_row..rows {
    let top = row * usize::from(CARD_HEIGHT + GUTTER);
    if top >= app.scroll + viewport {
      break;
    }
    let mut x = grid.x;
    for (column, &width) in widths.iter().enumerate() {
      let index = row * columns + column;
      if index >= app.results.len() {
        break;
      }
      let y = i32::from(grid.y) + top as i32 - app.scroll as i32;
      draw_card(buffer, app, context, index, (x, y), width, grid, hits);
      x += width + GUTTER;
    }
  }
  draw_scrollbar(buffer, Rect::new(grid.right() + 1, grid.y, 1, grid.height), app.scroll, lines, viewport);
}

#[allow(clippy::too_many_arguments)]
fn draw_card(
  buffer: &mut Buffer,
  app: &App,
  context: &mut Context<'_>,
  index: usize,
  (x, y): (u16, i32),
  width: u16,
  clip: Rect,
  hits: &mut HitMap,
) {
  let result = &app.results[index];
  let thumbnail_cells = (width.saturating_sub(4), THUMBNAIL_ROWS);
  let key = ImageKey {
    path: result.filepath.clone(),
    variant: Variant::Preview,
    fit: Fit::Natural,
    cells: thumbnail_cells,
    cell_pixels: context.cell_pixels,
  };
  let state = context.images.get(&key);
  let failed = matches!(state, ImageState::Failed(_));
  let ready = match state {
    ImageState::Ready { id, cells, offset } => Some((id, cells, offset)),
    _ => None,
  };

  // Render the card off-screen, then copy its visible rows, so cards clip at the grid's edges.
  let mut card = Buffer::empty(Rect::new(0, 0, width, CARD_HEIGHT));
  let selected = index == app.selected && app.focus == Focus::Results;
  let (border_type, mut border_style) = border(selected);
  if failed {
    border_style = Style::default().fg(Color::Red);
  }
  Block::default()
    .borders(Borders::ALL)
    .border_type(border_type)
    .border_style(border_style)
    .render(card.area, &mut card);
  let label = match result.score {
    Some(score) => format!("{score:.3}  {}", file_name(&result.filepath)),
    None => file_name(&result.filepath).to_string(),
  };
  let label_area = Rect::new(2, CARD_HEIGHT - 2, width.saturating_sub(4), 1);
  Paragraph::new(ellipsize(&label, usize::from(label_area.width))).style(muted()).render(label_area, &mut card);
  for row in 0..CARD_HEIGHT {
    let target_y = y + i32::from(row);
    if target_y < i32::from(clip.top()) || target_y >= i32::from(clip.bottom()) {
      continue;
    }
    for column in 0..width {
      if let Some(cell) = buffer.cell_mut((x + column, target_y as u16)) {
        *cell = card[(column, row)].clone();
      }
    }
  }
  if let Some((id, cells, offset)) = ready {
    let origin = (i32::from(x + 2 + offset.0), y + 1 + i32::from(offset.1));
    kitty::draw(buffer, id, origin, cells, clip);
  }

  let visible_top = y.max(i32::from(clip.top()));
  let visible_bottom = (y + i32::from(CARD_HEIGHT)).min(i32::from(clip.bottom()));
  if visible_bottom > visible_top {
    hits.cards.push((Rect::new(x, visible_top as u16, width, (visible_bottom - visible_top) as u16), index));
  }
}

fn draw_scrollbar(buffer: &mut Buffer, area: Rect, scroll: usize, lines: usize, viewport: usize) {
  if lines <= viewport || area.height == 0 {
    return;
  }
  let height = usize::from(area.height);
  let thumb = (height * viewport / lines).max(1);
  let start = (height - thumb) * scroll / (lines - viewport);
  for row in 0..height {
    let symbol = if (start..start + thumb).contains(&row) { "┃" } else { "│" };
    let style = if (start..start + thumb).contains(&row) { Style::default() } else { Style::default().fg(BLURRED) };
    buffer.set_string(area.x, area.y + row as u16, symbol, style);
  }
}

fn draw_detail(buffer: &mut Buffer, app: &mut App, context: &mut Context<'_>, area: Rect, hits: &mut HitMap) {
  let filmstrip_height = FILMSTRIP_HEIGHT.min(area.height / 2);
  let frame = Rect::new(area.x, area.y, area.width, area.height - filmstrip_height);
  let image_box = Rect::new(frame.x + 1, frame.y + 1, frame.width.saturating_sub(2), frame.height.saturating_sub(2));
  hits.detail_image = frame;
  let neighbors = usize::from((area.width / FILMSTRIP_SLOT_WIDTH).saturating_sub(1) / 2);
  app.filmstrip_neighbors = neighbors;

  let detail_key = |path: &str| ImageKey {
    path: path.to_string(),
    variant: Variant::Detail,
    fit: Fit::Natural,
    cells: (image_box.width, image_box.height),
    cell_pixels: context.cell_pixels,
  };
  let status = match app.selected_result() {
    None => Some("No results".to_string()),
    Some(result) => match context.images.get(&detail_key(&result.filepath)) {
      ImageState::Ready { id, cells, offset } => {
        let origin = (i32::from(image_box.x + offset.0), i32::from(image_box.y + offset.1));
        kitty::draw(buffer, id, origin, cells, image_box);
        None
      }
      ImageState::Loading => Some("Loading higher-resolution image…".to_string()),
      ImageState::Failed(error) => Some(format!("Unable to load image: {error}")),
    },
  };
  if let Some(status) = status {
    let line = Rect::new(frame.x + 1, frame.y + frame.height / 2, frame.width.saturating_sub(2), 1);
    Paragraph::new(ellipsize(&status, usize::from(line.width)))
      .style(muted())
      .alignment(Alignment::Center)
      .render(line, buffer);
  }
  // Load the neighbors too, so that browsing shows them right away.
  for neighbor in [app.selected.checked_sub(1), Some(app.selected + 1)].into_iter().flatten() {
    if let Some(result) = app.results.get(neighbor) {
      let _ = context.images.get(&detail_key(&result.filepath));
    }
  }

  let strip = Rect::new(area.x, frame.bottom(), area.width, filmstrip_height);
  let slots = 2 * neighbors + 1;
  // Spreading the slots' edges evenly keeps the selected slot centered when the width leaves a remainder.
  let slot_left = |slot: usize| (usize::from(strip.width) * slot / slots) as u16;
  let slot_width = |slot: usize| slot_left(slot + 1) - slot_left(slot);
  let thumbnail_frame = |slot_area: Rect, selected: bool| {
    if selected {
      return slot_area;
    }
    let frame_width = (slot_area.width * 9 / 10).max(1);
    let frame_height = 7.min(slot_area.height);
    Rect::new(
      slot_area.x + (slot_area.width - frame_width) / 2,
      slot_area.y + (slot_area.height - frame_height) / 2,
      frame_width,
      frame_height,
    )
  };
  let thumbnail_key = |path: &str, frame: Rect| ImageKey {
    path: path.to_string(),
    variant: Variant::Preview,
    fit: Fit::Fill,
    cells: (frame.width.saturating_sub(4), frame.height.saturating_sub(2)),
    cell_pixels: context.cell_pixels,
  };
  for slot in 0..slots {
    let offset = slot as isize - neighbors as isize;
    let slot_area = Rect::new(strip.x + slot_left(slot), strip.y, slot_width(slot), strip.height);
    let Some(result) = app.selected.checked_add_signed(offset).and_then(|index| app.results.get(index)) else {
      continue;
    };
    let selected = offset == 0;
    let frame = thumbnail_frame(slot_area, selected);
    let (border_type, border_style) = border(selected);
    Block::default().borders(Borders::ALL).border_type(border_type).border_style(border_style).render(frame, buffer);
    let key = thumbnail_key(&result.filepath, frame);
    let image_area = Rect::new(frame.x + 2, frame.y + 1, key.cells.0, key.cells.1);
    if image_area.width > 0
      && image_area.height > 0
      && let ImageState::Ready { id, cells, offset } = context.images.get(&key)
    {
      let origin = (i32::from(image_area.x + offset.0), i32::from(image_area.y + offset.1));
      kitty::draw(buffer, id, origin, cells, image_area);
    }
    hits.filmstrip.push((slot_area, offset));
  }
  // Load the previews hidden past each edge at the size of the slot browsing moves them into, so that it
  // reveals them without a flicker.
  for (hidden, slot) in [(app.selected.checked_sub(neighbors + 1), 0), (Some(app.selected + neighbors + 1), slots - 1)]
  {
    let frame = thumbnail_frame(Rect::new(strip.x, strip.y, slot_width(slot), strip.height), neighbors == 0);
    if let Some(result) = hidden.and_then(|index| app.results.get(index))
      && frame.width > 4
      && frame.height > 2
    {
      let _ = context.images.get(&thumbnail_key(&result.filepath, frame));
    }
  }
}

fn draw_footer(buffer: &mut Buffer, app: &App, path_line: Rect, hotkeys: Rect) {
  if app.show_selected_path
    && let Some(result) = app.selected_result()
  {
    let label = match result.score {
      Some(score) => format!("{score:.3}  {}", result.filepath),
      None => result.filepath.clone(),
    };
    Paragraph::new(ellipsize(&label, usize::from(path_line.width)))
      .style(muted())
      .alignment(Alignment::Center)
      .render(path_line, buffer);
  }
  let highlight = Style::default().bg(BLURRED).fg(Color::White);
  let mut keys = app.hotkeys();
  let width =
    |keys: &[(String, &str)]| keys.iter().map(|(key, label)| key.width() + label.width() + 5).sum::<usize>() - 2;
  // Hints are dropped whole, rather than cut, keeping the one that quits.
  while keys.len() > 1 && width(&keys) > usize::from(hotkeys.width) {
    keys.remove(keys.len() - 2);
  }
  let mut spans = Vec::new();
  for (index, (key, label)) in keys.into_iter().enumerate() {
    if index > 0 {
      spans.push(Span::raw("  "));
    }
    spans.push(Span::styled(format!(" {key} "), highlight));
    spans.push(Span::raw(format!(" {label}")));
  }
  Paragraph::new(Line::from(spans)).alignment(Alignment::Center).render(hotkeys, buffer);
}

fn draw_notifications(buffer: &mut Buffer, app: &App, area: Rect) {
  let width = 50.min(area.width.saturating_sub(4));
  let mut bottom = area.bottom();
  for notification in app.notifications.iter().rev() {
    let color = if notification.error { Color::Red } else { ACCENT };
    let block =
      Block::default().borders(Borders::ALL).border_type(BorderType::Thick).border_style(Style::default().fg(color));
    let text = vec![
      Line::styled(notification.title.clone(), Style::default().add_modifier(Modifier::BOLD)),
      Line::raw(notification.message.clone()),
    ];
    let paragraph =
      Paragraph::new(text).wrap(Wrap { trim: false }).block(block.padding(ratatui::widgets::Padding::horizontal(1)));
    // The text wraps within the borders and the padding, while the count includes the block's top and bottom.
    // A notification taller than the space left is cut short, as long as its title still fits.
    let height = u16::try_from(paragraph.line_count(width.saturating_sub(4))).unwrap_or(u16::MAX).min(bottom - area.y);
    if height < 3 {
      break;
    }
    let toast = Rect::new(area.right() - width - 2, bottom - height, width, height);
    bottom -= height;
    Clear.render(toast, buffer);
    paragraph.render(toast, buffer);
  }
}

#[cfg(test)]
mod tests {
  use std::collections::{BTreeSet, HashSet};
  use std::time::Duration;

  use crossbeam_channel::{Receiver, unbounded};
  use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
  use ratatui::Terminal;
  use ratatui::backend::TestBackend;

  use super::super::app::Effect;
  use super::super::images::Prepared;
  use super::super::worker::{Request, Response, TuiResult};
  use super::*;
  use crate::db::ImageCursor;

  /// The app drawn on an in-memory terminal.
  struct Screen {
    app: App,
    images: Images,
    loaded: Receiver<(ImageKey, Result<Prepared, String>)>,
    /// The images whose loads were handed to `images`.
    finished: HashSet<ImageKey>,
    terminal: Terminal<TestBackend>,
    hits: HitMap,
  }

  impl Screen {
    /// The app as it starts, with the request for its first results.
    fn new((width, height): (u16, u16)) -> (Self, Vec<Effect>) {
      let (app, effects) = App::new("/p".into(), "~/p".into(), 100);
      let (events, loaded) = unbounded();
      let screen = Screen {
        app,
        images: Images::new(events, |key, result| (key, result)),
        loaded,
        finished: HashSet::new(),
        terminal: Terminal::new(TestBackend::new(width, height)).unwrap(),
        hits: HitMap::default(),
      };
      (screen, effects)
    }

    /// The app showing `paths`: as search results for `query`, or as all images if it is empty.
    fn showing(query: &str, paths: &[String], size: (u16, u16)) -> Self {
      let (mut screen, mut effects) = Screen::new(size);
      if !query.is_empty() {
        effects = screen.search(query);
      }
      screen.respond(effects, paths, None);
      screen
    }

    fn press(&mut self, code: KeyCode) -> Vec<Effect> {
      self.app.on_key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn search(&mut self, query: &str) -> Vec<Effect> {
      for c in query.chars() {
        self.press(KeyCode::Char(c));
      }
      self.press(KeyCode::Enter)
    }

    /// Answers the requests in `effects` with `paths`, scored for searches, and returns the requests.
    fn respond(&mut self, effects: Vec<Effect>, paths: &[String], more: Option<ImageCursor>) -> Vec<Request> {
      let mut requests = Vec::new();
      for effect in effects {
        let Effect::Request(generation, request) = effect else { panic!("expected a request, got {effect:?}") };
        requests.push(request.clone());
        let scored = matches!(request, Request::Search { .. });
        let score = |index: usize| scored.then_some(0.9 - index as f64 / 10.0);
        let results =
          paths.iter().enumerate().map(|(index, path)| TuiResult { filepath: path.clone(), score: score(index) });
        let outcome = Ok((results.collect(), more.clone()));
        self.app.on_response(Response { generation, request, outcome, skipped: Vec::new() });
      }
      requests
    }

    fn draw(&mut self) -> Vec<String> {
      self.images.begin_frame();
      let Screen { app, images, terminal, hits, .. } = self;
      terminal.draw(|frame| *hits = draw(frame, app, &mut Context { images, cell_pixels: (10, 20) })).unwrap();
      self.images.end_frame();
      let buffer = self.terminal.backend().buffer();
      let rows = buffer.content().chunks(usize::from(buffer.area.width));
      rows.map(|row| row.iter().map(|cell| cell.symbol()).collect()).collect()
    }

    /// The line below the results, which shows the selected result's path.
    fn selected_path(&mut self) -> String {
      let lines = self.draw();
      lines[lines.len() - 2].trim().to_string()
    }

    /// The paths of the images the last frame asked for at the size of `variant`.
    fn requested(&self, variant: Variant) -> Vec<&str> {
      let keys = self.images.requested().iter().filter(|key| key.variant == variant);
      keys.map(|key| key.path.as_str()).collect::<BTreeSet<&str>>().into_iter().collect()
    }

    /// The filmstrip thumbnails of `path` that the last frame asked for.
    fn thumbnails(&self, path: &str) -> Vec<ImageKey> {
      self.images.requested().iter().filter(|key| key.fit == Fit::Fill && key.path == path).cloned().collect()
    }

    /// Finishes loading the images the last frame asked for.
    fn load(&mut self) {
      let wanted = self.images.requested().clone();
      while !wanted.is_subset(&self.finished) {
        let (key, result) = self.loaded.recv_timeout(Duration::from_secs(30)).expect("the images load");
        self.images.loaded(key.clone(), result);
        self.finished.insert(key);
      }
    }

    fn shows_image_in(&self, area: Rect) -> bool {
      let buffer = self.terminal.backend().buffer();
      area.positions().any(|position| buffer[position].symbol().starts_with('\u{10EEEE}'))
    }
  }

  fn paths(count: usize) -> Vec<String> {
    (0..count).map(|index| format!("/p/{index}.jpg")).collect()
  }

  #[test]
  fn shows_what_is_searched_and_how_the_results_are_ordered() {
    let mut screen = Screen::showing("", &paths(2), (100, 40));
    let text = screen.draw().join("\n");
    assert!(text.contains("Search images…"));
    assert!(text.contains("~/p · Including subfolders") && text.contains("All images · Recently modified first"));
    assert!(text.contains(" 0.jpg ") && text.contains(" 1.jpg "));

    let mut screen = Screen::showing("cat", &paths(2), (100, 40));
    let text = screen.draw().join("\n");
    assert!(text.contains("┃cat ") && !text.contains("Search images…"));
    assert!(text.contains("Search results · Most similar first"));
    assert!(text.contains(" 0.900  0.jpg ") && text.contains(" 0.800  1.jpg "));
  }

  #[test]
  fn shows_the_path_of_the_selected_result_below_the_results() {
    let mut screen = Screen::showing("", &paths(2), (100, 40));
    assert_eq!(screen.selected_path(), "");
    screen.press(KeyCode::Down);
    assert_eq!(screen.selected_path(), "/p/0.jpg");

    let mut screen = Screen::showing("cat", &paths(2), (100, 40));
    assert_eq!(screen.selected_path(), "");
    screen.press(KeyCode::Down);
    screen.press(KeyCode::Right);
    assert_eq!(screen.selected_path(), "0.800  /p/1.jpg");
    screen.press(KeyCode::Enter);
    assert_eq!(screen.selected_path(), "0.800  /p/1.jpg");
    // New results hide the path until one of them is selected.
    screen.press(KeyCode::Esc);
    screen.press(KeyCode::Char('/'));
    let effects = screen.search("s");
    screen.respond(effects, &paths(1), None);
    assert_eq!(screen.selected_path(), "");
  }

  #[test]
  fn shows_the_search_status_on_the_search_field() {
    let (mut screen, effects) = Screen::new((100, 40));
    assert!(screen.draw()[1].contains("Searching…"));
    screen.respond(effects, &paths(1), None);
    let top = &screen.draw()[1];
    assert!(!top.contains("Searching…") && !top.contains("No results"), "{top}");
    let effects = screen.search("cat");
    assert!(screen.draw()[1].contains("Searching…"));
    screen.respond(effects, &[], None);
    assert!(screen.draw()[1].contains("No results"));
  }

  #[test]
  fn underlines_images_in_the_query_and_hints_at_those_left_out() {
    let (mut screen, _) = Screen::new((100, 40));
    let query = "cat + ./a.jpg - ./b.jpg + https://x/c.jpg";
    let effects = screen.search(query);
    let Some(Effect::Request(generation, request)) = effects.into_iter().next() else { panic!("expected a request") };
    let skipped = vec![("./b.jpg".into(), Skipped::NotFound), ("https://x/c.jpg".into(), Skipped::NotDownloaded)];
    screen.app.on_response(Response { generation, request, outcome: Ok((Vec::new(), None)), skipped });
    let lines = screen.draw();
    assert!(lines[1].contains(" No results · Press Enter to search by the URL "), "{}", lines[1]);
    let buffer = screen.terminal.backend().buffer();
    let style_of = |term: &str| {
      let column = query.find(term).unwrap() as u16 + 2;
      let cell = &buffer[(column, 2)];
      (cell.modifier, cell.fg)
    };
    assert_eq!(style_of("cat"), (Modifier::empty(), Color::Reset));
    assert_eq!(style_of("./a.jpg"), (Modifier::UNDERLINED, Color::Reset));
    assert_eq!(style_of("./b.jpg"), (Modifier::UNDERLINED, Color::Red));
    assert_eq!(style_of("https"), (Modifier::UNDERLINED | Modifier::DIM, Color::Reset));
    // The signs between the terms are not underlined.
    assert_eq!(style_of("+ ./a"), (Modifier::empty(), Color::Reset));
  }

  #[test]
  fn shows_completions_by_name_under_the_term_they_complete() {
    // Types `text` and lists the folder of its last path as `names`.
    fn type_path(screen: &mut Screen, text: &str, names: &[&str]) {
      for c in text.chars() {
        screen.press(KeyCode::Char(c));
      }
      let target = screen.app.completion_target().unwrap();
      let (folder, _) = crate::tui::complete::split(&target).unwrap();
      screen.app.listed(folder.into(), names.iter().map(|name| name.to_string()).collect());
    }
    let mut screen = Screen::showing("", &paths(3), (100, 40));
    type_path(&mut screen, "cat + ./photos/c", &["cat.jpg", "cats/", "cow.png"]);
    screen.press(KeyCode::Down);
    screen.press(KeyCode::Down);
    let lines = screen.draw();
    // The rest of the selected path follows the query, dimmed.
    assert!(lines[2].contains("cat + ./photos/cats/"), "{}", lines[2]);
    let buffer = screen.terminal.backend().buffer();
    let ghost = (2 + "cat + ./photos/c".len()) as u16;
    assert!(buffer[(ghost, 2)].modifier.contains(Modifier::DIM));
    assert!(!buffer[(ghost - 1, 2)].modifier.contains(Modifier::DIM));
    // The dropdown hangs from the search field's bottom border, at the term being completed.
    let column = 2 + "cat + ".len();
    let row = |index: usize| lines[3 + index].chars().skip(column).take(11).collect::<String>();
    assert_eq!(
      [row(0), row(1), row(2), row(3), row(4)],
      ["┳━━━━━━━━━┳", "┃ cat.jpg ┃", "┃ cats/   ┃", "┃ cow.png ┃", "┗━━━━━━━━━┛"]
    );
    // They cover the field's bottom title without moving it.
    assert!(lines[3].starts_with(" ┗ ~/p ·┳━━━━━━━━━┳subfolders "), "{}", lines[3]);
    let buffer = screen.terminal.backend().buffer();
    let reversed = |row: usize| buffer[(column as u16 + 2, 3 + row as u16)].modifier.contains(Modifier::REVERSED);
    assert_eq!((reversed(1), reversed(2), reversed(3)), (false, true, false));
    assert_eq!(screen.hits.completions, Rect::new(column as u16, 3, 11, 5));
    // Near the right edge, they move left to fit.
    let mut narrow = Screen::showing("", &paths(3), (40, 40));
    type_path(&mut narrow, "a long query to the right edge + ./c/", &["a-long-name.jpg", "b.jpg"]);
    let lines = narrow.draw();
    // Where their side meets the field's, it continues it.
    assert!(lines[3].trim_end().ends_with("┳━━━━━━━━━━━━━━━━━┫"), "{}", lines[3]);
    // The grid's scrollbar is right of the field, in the last column.
    assert!(lines[4].strip_suffix('┃').is_some_and(|row| row.ends_with("┃ a-long-name.jpg ┃")), "{}", lines[4]);

    // In a short terminal, fewer of them are shown, keeping the selected one in view.
    let mut short = Screen::showing("", &paths(3), (100, 12));
    let names: Vec<String> = (0..9).map(|index| format!("c{index}.jpg")).collect();
    type_path(&mut short, "./c", &names.iter().map(String::as_str).collect::<Vec<_>>());
    for _ in 0..6 {
      short.press(KeyCode::Down);
    }
    let lines = short.draw();
    let shown: Vec<&str> = lines[4..10]
      .iter()
      .filter_map(|line| line.split_whitespace().find(|word| word.starts_with("c") && word.ends_with(".jpg")))
      .collect();
    assert_eq!(shown, ["c1.jpg", "c2.jpg", "c3.jpg", "c4.jpg", "c5.jpg"], "{}", lines.join("\n"));
    // Their right border shows where the shown ones are among all of them.
    let border = lines[4].chars().position(|c| c == 'c').unwrap() + "c1.jpg ".len();
    let scrollbar: String = lines[4..9].iter().map(|line| line.chars().nth(border).unwrap()).collect();
    assert_eq!(scrollbar, "┃┃│││", "{}", lines.join("\n"));

    // A backslash is part of a name, except on Windows.
    let mut backslash = Screen::showing("", &paths(3), (100, 40));
    type_path(&mut backslash, "./a", &["a\\cat.jpg"]);
    assert_eq!(backslash.draw()[4].contains(" a\\cat.jpg "), cfg!(not(windows)));

    // Long names are cut in the middle to keep them narrow.
    let mut long = Screen::showing("", &paths(3), (100, 40));
    let name = format!("{}-edited.jpg", "a".repeat(50));
    type_path(&mut long, "./a", &[&name, "b.jpg"]);
    long.draw();
    assert_eq!(long.hits.completions.width, COMPLETIONS_MAX_WIDTH);
    assert!(long.draw()[4].contains(&format!(" {}…{}-edited.jpg ", "a".repeat(18), "a".repeat(6))));

    // Leaving the search field closes them.
    screen.press(KeyCode::Esc);
    screen.press(KeyCode::Esc);
    assert!(!screen.draw().join("\n").contains("cow.png"));
    assert_eq!(screen.app.focus, Focus::Results);
  }

  #[test]
  fn the_footer_drops_whole_hints_that_do_not_fit_keeping_quit() {
    let footer = |width: u16| {
      let mut screen = Screen::showing("", &paths(3), (width, 30));
      screen.press(KeyCode::Down);
      screen.draw().last().unwrap().trim().to_string()
    };
    let all = "/  Search   o  Preview   +/-  More/less like this   y  Copy   p  Copy path   s  Download   ^C  Quit";
    assert_eq!(footer(102), all);
    assert_eq!(footer(101), all.replace("s  Download   ", ""));
    assert_eq!(footer(73), "/  Search   o  Preview   +/-  More/less like this   y  Copy   ^C  Quit");
    assert_eq!(footer(12), "^C  Quit");
  }

  #[test]
  fn shows_notifications_with_their_titles() {
    let mut screen = Screen::showing("", &paths(1), (100, 40));
    screen.app.notify("cat.jpg", "Path copied", false);
    let lines = screen.draw();
    let title = lines.iter().position(|line| line.contains(" cat.jpg ")).expect("the title is shown");
    assert!(lines[title + 1].contains(" Path copied "));
  }

  #[test]
  fn loads_previews_only_for_the_cards_on_screen() {
    let paths = paths(100);
    let mut screen = Screen::showing("", &paths, (80, 25));
    screen.draw();
    // Three columns of cards fit, and two rows of them are at least partly visible.
    assert_eq!(screen.requested(Variant::Preview), paths[..6]);
    assert_eq!(screen.hits.cards.iter().map(|(_, index)| *index).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
    screen.app.scroll_grid(isize::MAX, screen.hits.grid_lines);
    screen.draw();
    let requested = screen.requested(Variant::Preview);
    assert!(requested.contains(&"/p/99.jpg") && !requested.contains(&"/p/0.jpg"), "{requested:?}");
    assert!(requested.len() <= 6 && screen.requested(Variant::Detail).is_empty());
  }

  #[test]
  fn moving_down_keeps_the_selection_on_screen_and_loads_the_next_page_near_the_end() {
    let paths = paths(26);
    let more = ImageCursor { modified_at: 2.0, filepath: paths[24].clone() };
    let (mut screen, effects) = Screen::new((80, 24));
    screen.respond(effects, &paths[..25], Some(more.clone()));
    let mut requests = Vec::new();
    for _ in 0..10 {
      screen.press(KeyCode::Down);
      screen.draw();
      let selected = screen.hits.cards.iter().find(|(_, index)| *index == screen.app.selected);
      assert_eq!(selected.map(|(area, _)| area.height), Some(CARD_HEIGHT));
      let effects = screen.app.after_frame(screen.hits.grid_lines);
      requests.extend(screen.respond(effects, &paths[25..], None));
    }
    assert_eq!(requests, [Request::Browse(Some(more))]);
    assert_eq!((screen.app.results.len(), screen.app.selected), (26, 25));
  }

  #[test]
  fn scrolling_to_the_end_shows_the_next_batch_of_search_results() {
    let (mut screen, _) = Screen::new((80, 24));
    let effects = screen.search("cat");
    screen.respond(effects, &paths(150), None);
    screen.draw();
    assert!(screen.app.after_frame(screen.hits.grid_lines).is_empty());
    assert_eq!(screen.app.results.len(), 100);
    screen.app.scroll_grid(isize::MAX, screen.hits.grid_lines);
    screen.draw();
    assert!(screen.app.after_frame(screen.hits.grid_lines).is_empty());
    assert_eq!(screen.app.results.len(), 150);
  }

  #[test]
  fn the_detail_view_loads_the_shown_image_and_its_neighbors_at_full_size() {
    let paths = paths(5);
    let mut screen = Screen::showing("", &paths, (100, 40));
    screen.app.select(2);
    screen.press(KeyCode::Enter);
    screen.draw();
    assert_eq!(screen.requested(Variant::Detail), paths[1..4]);
    assert_eq!(screen.requested(Variant::Preview), paths[..]);
    screen.press(KeyCode::Left);
    screen.draw();
    assert_eq!(screen.requested(Variant::Detail), paths[..3]);
    screen.press(KeyCode::Left);
    screen.draw();
    assert_eq!(screen.requested(Variant::Detail), paths[..2]);
  }

  #[test]
  fn the_filmstrip_fits_the_terminal_and_centers_the_selection() {
    let paths = paths(9);
    for (width, height, thumbnails) in [(100, 40, 5), (81, 24, 5), (40, 16, 1), (160, 40, 9)] {
      let mut screen = Screen::showing("", &paths, (width, height));
      screen.app.select(4);
      screen.press(KeyCode::Enter);
      screen.draw();
      let neighbors = thumbnails / 2;
      let offsets: Vec<isize> = screen.hits.filmstrip.iter().map(|(_, offset)| *offset).collect();
      assert_eq!(offsets, (-neighbors..=neighbors).collect::<Vec<_>>(), "{width}x{height}");
      let (center, _) = screen.hits.filmstrip[neighbors.unsigned_abs()];
      assert!((2 * center.x + center.width).abs_diff(width) <= 1, "{width}x{height}");
      assert!(screen.hits.detail_image.height > 0, "{width}x{height}");
    }

    // Slots before the first result and after the last one stay empty.
    let mut screen = Screen::showing("", &paths, (100, 40));
    screen.press(KeyCode::Down);
    screen.press(KeyCode::Enter);
    screen.draw();
    assert_eq!(screen.hits.filmstrip.iter().map(|(_, offset)| *offset).collect::<Vec<_>>(), [0, 1, 2]);
  }

  #[test]
  fn the_filmstrip_enlarges_the_selection_and_preloads_the_thumbnail_browsing_reveals_next() {
    let paths = paths(7);
    let mut screen = Screen::showing("", &paths, (100, 40));
    screen.app.select(2);
    screen.press(KeyCode::Enter);
    screen.draw();
    let (selected, neighbor) = (&screen.thumbnails(&paths[2])[0], &screen.thumbnails(&paths[3])[0]);
    assert!(selected.cells.0 > neighbor.cells.0 && selected.cells.1 > neighbor.cells.1);
    // The filmstrip shows two neighbors on each side; the next one is loaded while still hidden.
    let preloaded = screen.thumbnails(&paths[5]);
    assert_eq!((preloaded.len(), screen.thumbnails(&paths[6]).len()), (1, 0));

    screen.press(KeyCode::Right);
    screen.draw();
    assert_eq!(screen.hits.filmstrip.len(), 5);
    assert_eq!(screen.thumbnails(&paths[5]), preloaded);
    assert_eq!(screen.thumbnails(&paths[6]).len(), 1);
  }

  #[test]
  fn the_detail_view_explains_what_it_cannot_show() {
    let directory = tempfile::tempdir().unwrap();
    let image = directory.path().join("image.png");
    image::RgbImage::from_pixel(80, 60, image::Rgb([200, 30, 30])).save(&image).unwrap();
    let paths = [image, directory.path().join("missing.png")].map(|path| path.to_str().unwrap().to_string());
    let mut screen = Screen::showing("", &paths, (100, 40));
    screen.press(KeyCode::Down);
    screen.press(KeyCode::Enter);
    assert!(screen.draw().join("\n").contains("Loading higher-resolution image…"));
    assert!(!screen.shows_image_in(screen.hits.detail_image));
    screen.load();
    assert!(!screen.draw().join("\n").contains("Loading higher-resolution image…"));
    assert!(screen.shows_image_in(screen.hits.detail_image));

    screen.press(KeyCode::Right);
    assert!(screen.draw().join("\n").contains("Unable to load image: "));
    assert!(!screen.shows_image_in(screen.hits.detail_image));

    let mut screen = Screen::showing("", &[], (100, 40));
    screen.press(KeyCode::Down);
    screen.press(KeyCode::Char('o'));
    let lines = screen.draw();
    let frame = screen.hits.detail_image;
    assert!(lines[usize::from(frame.y)..usize::from(frame.bottom())].iter().any(|line| line.contains("No results")));
  }

  #[test]
  fn notifications_fit_their_wrapped_text() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    // Wrapping at the spaces needs more rows than the characters alone would fill.
    let path = "/home/user/Pictures/Summer2024 Holiday_in_the_Alps_July_2024 IMG_20240712_183015_edited.jpg";
    app.notify("Image is already local", path, false);
    let area = Rect::new(0, 0, 60, 20);
    let mut buffer = Buffer::empty(area);
    draw_notifications(&mut buffer, &app, area);
    let shown: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
    assert!(shown.contains("IMG_20240712_183015_edited.jpg"), "{shown}");
  }

  #[test]
  fn cuts_short_notifications_taller_than_the_screen() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    app.notify("Cannot open the image", "word ".repeat(100), true);
    let area = Rect::new(0, 0, 60, 5);
    let mut buffer = Buffer::empty(area);
    draw_notifications(&mut buffer, &app, area);
    let shown: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
    assert!(shown.contains("Cannot open the image"), "{shown}");
  }

  #[test]
  fn notifications_wrap_within_their_borders() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    // The two words fit on one 50-column row, but not within the borders and padding.
    app.notify("Copied", format!("{} {}", "a".repeat(23), "b".repeat(24)), false);
    let area = Rect::new(0, 0, 60, 20);
    let mut buffer = Buffer::empty(area);
    draw_notifications(&mut buffer, &app, area);
    let shown: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
    assert!(shown.contains(&"b".repeat(24)), "{shown}");
  }

  #[test]
  fn fits_as_many_columns_as_possible() {
    assert_eq!(grid_columns(10), [10]);
    assert_eq!(grid_columns(24), [24]);
    assert_eq!(grid_columns(49), [24, 24]);
    assert_eq!(grid_columns(80), [26, 26, 26]);
    assert_eq!(grid_columns(81), [27, 26, 26]);
  }

  #[test]
  fn ellipsizes_long_text() {
    assert_eq!(ellipsize("abcdef", 4), "abc…");
    assert_eq!(ellipsize("abc", 4), "abc");
    assert_eq!(ellipsize_middle("IMG_1234_edited.jpg", 11), "IMG_1…d.jpg");
    assert_eq!(ellipsize_middle("abc", 4), "abc");
    // Wide characters take two columns each.
    assert_eq!(ellipsize("猫猫猫", 4), "猫…");
    assert_eq!(ellipsize("猫猫", 4), "猫猫");
    // An emoji joined from several characters is kept whole.
    assert_eq!(ellipsize("👩\u{200d}💻👩\u{200d}💻ab", 4), "👩\u{200d}💻…");
    assert_eq!(ellipsize("abc", 0), "");
  }

  #[test]
  fn places_the_cursor_after_wide_characters() {
    let (mut app, _) = App::new("/p".into(), "~/p".into(), 100);
    let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(20, 3)).unwrap();
    let mut cursor_after = |text: &str| {
      app.input.text = text.into();
      app.input.cursor = text.chars().count();
      terminal
        .draw(|frame| {
          draw_input(frame, &app, frame.area());
        })
        .unwrap();
      (terminal.get_cursor_position().unwrap().x, terminal.backend().buffer()[(1, 1)].symbol().to_string())
    };
    assert_eq!(cursor_after("猫"), (3, "猫".into()));
    // Ten characters take 20 columns, so the field scrolls past the first two to fit the cursor in its 17.
    assert_eq!(cursor_after("一二三四五六七八九十"), (17, "三".into()));
    // A woman, a zero-width joiner, and a laptop make one emoji two columns wide.
    assert_eq!(cursor_after("\u{1F469}\u{200D}\u{1F4BB}a"), (4, "\u{1F469}\u{200D}\u{1F4BB}".into()));
  }
}
