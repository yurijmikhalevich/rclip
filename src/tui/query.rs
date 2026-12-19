//! Parses the search field as the command line parses a query: terms joined with `+` and `-`, e.g.
//! `cat + "2:./dog.jpg" - fence`.

use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sign {
  Add,
  Subtract,
}

#[derive(Debug, PartialEq)]
pub struct Term {
  /// `None` for the main term.
  pub sign: Option<Sign>,
  pub text: String,
  /// Where the term is in the parsed text, in characters, with its quotes.
  pub span: Range<usize>,
}

/// Whitespace separates words, and a word that is only `+` or `-` starts a term to add or subtract. Unlike on the
/// command line, the words between two signs make one term, so text needs no quotes. Only the first term may be
/// the main one.
pub fn parse(text: &str) -> Vec<Term> {
  let mut terms = Vec::new();
  let mut sign = None;
  let mut words: Vec<Word> = Vec::new();
  let mut push = |sign, words: &mut Vec<Word>| {
    if let (Some(first), Some(last)) = (words.first(), words.last()) {
      let text = words.iter().map(|word| word.text.as_str()).collect::<Vec<_>>().join(" ");
      terms.push(Term { sign, text, span: first.span.start..last.span.end });
    }
    words.clear();
  };
  for word in split_words(text).0 {
    if !word.quoted && (word.text == "+" || word.text == "-") {
      push(sign, &mut words);
      sign = Some(if word.text == "+" { Sign::Add } else { Sign::Subtract });
    } else if !word.text.is_empty() {
      words.push(word);
    }
  }
  push(sign, &mut words);
  terms
}

/// `text` with the quote it leaves open, if any, closed, so that more terms can follow it.
pub fn close_quote(text: &str) -> String {
  let (_, open) = split_words(text);
  text.chars().chain(open).collect()
}

struct Word {
  text: String,
  /// Whether any of it was quoted or escaped.
  quoted: bool,
  /// Whether it starts with a quote, after which single quotes can quote more of it, as in `'cat'\''s.jpg'`.
  starts_quoted: bool,
  span: Range<usize>,
}

/// Splits `text` into words as a shell does, so that pasted and dropped paths keep their spaces. Double quotes keep
/// whitespace and signs in a word. So do single quotes, but only in a word that starts with a quote, as an apostrophe
/// in text is no quote. Outside Windows, whose paths use it, a backslash escapes the character after it, as in a dropped
/// path. An unclosed quote runs to the end, as it does while it is typed, and is returned with the words.
fn split_words(text: &str) -> (Vec<Word>, Option<char>) {
  let escapes = !cfg!(windows);
  let mut words = Vec::new();
  let mut word: Option<Word> = None;
  let mut quote = None;
  let mut chars = text.chars().enumerate().peekable();
  while let Some((index, c)) = chars.next() {
    if quote.is_none() && c.is_whitespace() {
      words.extend(word.take());
      continue;
    }
    let current =
      word.get_or_insert_with(|| Word { text: String::new(), quoted: false, starts_quoted: false, span: index..index });
    if current.span.is_empty() {
      current.starts_quoted = c == '"' || c == '\'';
    }
    let mut end = index + 1;
    let syntax = match (quote, c) {
      (None, '"') => {
        quote = Some('"');
        true
      }
      (None, '\'') if current.starts_quoted => {
        quote = Some('\'');
        true
      }
      (Some(open), c) if c == open => {
        quote = None;
        true
      }
      (None | Some('"'), '\\') if escapes && chars.peek().is_some() => {
        let (next_index, next) = chars.next().expect("a character follows");
        // In double quotes, as in a shell, a backslash only escapes a quote or another backslash.
        if quote.is_some() && next != '"' && next != '\\' {
          current.text.push('\\');
        }
        current.text.push(next);
        end = next_index + 1;
        true
      }
      (_, c) => {
        current.text.push(c);
        false
      }
    };
    current.quoted |= syntax;
    current.span.end = end;
  }
  words.extend(word);
  (words, quote)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The main term and the terms to add and subtract.
  fn parsed(text: &str) -> (String, Vec<String>, Vec<String>) {
    let terms = parse(text);
    let with = |sign| terms.iter().filter(|term| term.sign == sign).map(|term| term.text.clone()).collect::<Vec<_>>();
    (with(None).concat(), with(Some(Sign::Add)), with(Some(Sign::Subtract)))
  }

  fn terms(main: &str, add: &[&str], subtract: &[&str]) -> (String, Vec<String>, Vec<String>) {
    let strings = |terms: &[&str]| terms.iter().map(|term| term.to_string()).collect();
    (main.into(), strings(add), strings(subtract))
  }

  #[test]
  fn splits_terms_at_signs_like_the_command_line() {
    assert_eq!(parsed("cat"), terms("cat", &[], &[]));
    assert_eq!(parsed("horse + stripes"), terms("horse", &["stripes"], &[]));
    assert_eq!(parsed("apple - fruit"), terms("apple", &[], &["fruit"]));
    assert_eq!(parsed("a + b - c + d"), terms("a", &["b", "d"], &["c"]));
    assert_eq!(
      parsed("\"2:golden retriever\" + \"./swimming pool.jpg\""),
      terms("2:golden retriever", &["./swimming pool.jpg"], &[])
    );
  }

  #[test]
  fn joins_the_words_of_a_term_without_quotes() {
    assert_eq!(parsed("  a  photo\tof a cat  -  dog "), terms("a photo of a cat", &[], &["dog"]));
  }

  #[test]
  fn keeps_signs_inside_words_and_quotes() {
    assert_eq!(parsed("t-shirt +1 -5 1+1"), terms("t-shirt +1 -5 1+1", &[], &[]));
    assert_eq!(parsed("black \"-\" white '+'"), terms("black - white +", &[], &[]));
    assert_eq!(parsed("\"a + b\" - c"), terms("a + b", &[], &["c"]));
  }

  #[test]
  fn a_query_may_only_add_or_subtract() {
    assert_eq!(parsed("- fence"), terms("", &[], &["fence"]));
    assert_eq!(parsed("+ dog - cat"), terms("", &["dog"], &["cat"]));
  }

  #[test]
  fn ignores_terms_that_are_not_typed_yet() {
    assert_eq!(parsed("cat + "), terms("cat", &[], &[]));
    assert_eq!(parsed("cat + - dog"), terms("cat", &[], &["dog"]));
    assert!(parse("").is_empty());
    assert!(parse(" + - \"\" '' ").is_empty());
  }

  #[test]
  fn an_unclosed_quote_runs_to_the_end() {
    assert_eq!(parsed("cat - \"big dog + "), terms("cat", &[], &["big dog + "]));
    assert_eq!(parsed("cat - './big dog"), terms("cat", &[], &["./big dog"]));
  }

  #[test]
  fn single_quotes_quote_only_from_the_start_of_a_word() {
    assert_eq!(parsed("a cat's toy - 'big + dog'"), terms("a cat's toy", &[], &["big + dog"]));
    assert_eq!(parsed("'/photos/My Photo.jpg' + x"), terms("/photos/My Photo.jpg", &["x"], &[]));
    // Shells quote an apostrophe in a single-quoted name by closing the quotes around it.
    assert_eq!(parsed(r#"'/p/cat'"'"'s.jpg' - cat's"#), terms("/p/cat's.jpg", &[], &["cat's"]));
  }

  #[cfg(not(windows))]
  #[test]
  fn a_backslash_escapes_the_next_character_as_in_dropped_paths() {
    assert_eq!(parsed(r"/photos/My\ Photo\ \(1\).jpg - \-"), terms("/photos/My Photo (1).jpg", &[], &["-"]));
    assert_eq!(parsed(r#""a \"b\" \c\\" \"#), terms(r#"a "b" \c\ \"#, &[], &[]));
    assert_eq!(parsed(r"'/p/cat'\''s.jpg'"), terms("/p/cat's.jpg", &[], &[]));
  }

  #[cfg(windows)]
  #[test]
  fn backslashes_are_part_of_windows_paths() {
    assert_eq!(parsed(r#""C:\My Photos\cat.jpg" - C:\dog.jpg"#), terms(r"C:\My Photos\cat.jpg", &[], &[r"C:\dog.jpg"]));
  }

  #[test]
  fn spans_cover_each_term_with_its_quotes() {
    let text = r#"cat  +  "big dog" - 2:./a\ b.jpg"#;
    let chars: Vec<char> = text.chars().collect();
    let spans: Vec<String> = parse(text).into_iter().map(|term| chars[term.span].iter().collect()).collect();
    assert_eq!(spans, ["cat", "\"big dog\"", r"2:./a\ b.jpg"]);
  }

  #[test]
  fn closes_the_quote_left_open() {
    assert_eq!(close_quote("\"./My Photos/"), "\"./My Photos/\"");
    assert_eq!(close_quote("'./cat"), "'./cat'");
    assert_eq!(close_quote("\"cat\" + dog's"), "\"cat\" + dog's");
  }
}
