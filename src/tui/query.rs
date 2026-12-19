//! Parses the search field as the command line parses a query: terms joined with `+` and `-`, e.g.
//! `cat + "2:dog" - fence`.

/// The main term and the terms added to and subtracted from it.
#[derive(Debug, Default, PartialEq)]
pub struct Terms {
  pub main: String,
  pub add: Vec<String>,
  pub subtract: Vec<String>,
}

#[derive(Clone, Copy)]
enum Sign {
  Add,
  Subtract,
}

impl Terms {
  pub fn is_empty(&self) -> bool {
    self.main.is_empty() && self.add.is_empty() && self.subtract.is_empty()
  }

  /// Adds `term` to the terms its sign leads, or makes it the main term if it has none.
  fn push(&mut self, sign: Option<Sign>, term: String) {
    if term.is_empty() {
      return;
    }
    match sign {
      None => self.main = term,
      Some(Sign::Add) => self.add.push(term),
      Some(Sign::Subtract) => self.subtract.push(term),
    }
  }
}

/// Whitespace separates words, and a word that is only `+` or `-` starts a term to add or subtract. Unlike on the
/// command line, the words between two signs make one term, so text needs no quotes. Double quotes keep whitespace
/// and signs in a word; an unclosed quote runs to the end, as it does while it is typed.
pub fn parse(text: &str) -> Terms {
  let mut terms = Terms::default();
  let mut sign = None;
  let mut words: Vec<String> = Vec::new();
  for (word, quoted) in split_words(text) {
    if !quoted && (word == "+" || word == "-") {
      terms.push(sign, words.join(" "));
      words.clear();
      sign = Some(if word == "+" { Sign::Add } else { Sign::Subtract });
    } else if !word.is_empty() {
      words.push(word);
    }
  }
  terms.push(sign, words.join(" "));
  terms
}

/// The words of `text`, each with whether any of it was quoted.
fn split_words(text: &str) -> Vec<(String, bool)> {
  let mut words = Vec::new();
  let mut word: Option<(String, bool)> = None;
  let mut in_quotes = false;
  for c in text.chars() {
    if c == '"' {
      in_quotes = !in_quotes;
      word.get_or_insert_default().1 = true;
    } else if c.is_whitespace() && !in_quotes {
      words.extend(word.take());
    } else {
      word.get_or_insert_default().0.push(c);
    }
  }
  words.extend(word);
  words
}

#[cfg(test)]
mod tests {
  use super::*;

  fn terms(main: &str, add: &[&str], subtract: &[&str]) -> Terms {
    let strings = |terms: &[&str]| terms.iter().map(|term| term.to_string()).collect();
    Terms { main: main.into(), add: strings(add), subtract: strings(subtract) }
  }

  #[test]
  fn splits_terms_at_signs_like_the_command_line() {
    assert_eq!(parse("cat"), terms("cat", &[], &[]));
    assert_eq!(parse("horse + stripes"), terms("horse", &["stripes"], &[]));
    assert_eq!(parse("apple - fruit"), terms("apple", &[], &["fruit"]));
    assert_eq!(parse("a + b - c + d"), terms("a", &["b", "d"], &["c"]));
    assert_eq!(
      parse("\"2:golden retriever\" + \"0.5:sports car\""),
      terms("2:golden retriever", &["0.5:sports car"], &[])
    );
  }

  #[test]
  fn joins_the_words_of_a_term_without_quotes() {
    assert_eq!(parse("  a  photo\tof a cat  -  dog "), terms("a photo of a cat", &[], &["dog"]));
  }

  #[test]
  fn keeps_signs_inside_words_and_quotes() {
    assert_eq!(parse("t-shirt +1 -5 1+1"), terms("t-shirt +1 -5 1+1", &[], &[]));
    assert_eq!(parse("black \"-\" white"), terms("black - white", &[], &[]));
    assert_eq!(parse("\"a + b\" - c"), terms("a + b", &[], &["c"]));
  }

  #[test]
  fn a_query_may_only_add_or_subtract() {
    assert_eq!(parse("- fence"), terms("", &[], &["fence"]));
    assert_eq!(parse("+ dog - cat"), terms("", &["dog"], &["cat"]));
  }

  #[test]
  fn ignores_terms_that_are_not_typed_yet() {
    assert_eq!(parse("cat + "), terms("cat", &[], &[]));
    assert_eq!(parse("cat + - dog"), terms("cat", &[], &["dog"]));
    assert!(parse("").is_empty());
    assert!(parse(" + - \"\" ").is_empty());
  }

  #[test]
  fn an_unclosed_quote_runs_to_the_end() {
    assert_eq!(parse("cat - \"big dog + "), terms("cat", &[], &["big dog + "]));
  }
}
