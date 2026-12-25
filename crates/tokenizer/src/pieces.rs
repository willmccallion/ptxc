//! Text split into the pieces BPE merges within, as the pattern in Qwen's
//! `tokenizer.json` splits it.

use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// The pattern [`pieces`] matches, the one kind of split it knows.
// NOTE: `tokenizers` runs the pattern on a regex engine that looks ahead and
// backtracks. Its alternatives start with different kinds of characters, so
// each is a scan here, and text is read once.
pub(crate) const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The endings of English words split off after an apostrophe.
const ENDINGS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

/// What a character is to the pattern.
// NOTE: `tokenizers`' regex engine knows the characters of an older Unicode
// and takes a letter added since for a symbol, so a word written in one is
// split elsewhere. The two agree on every character both know.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Letter,
    Number,
    /// `\r` or `\n`.
    Newline,
    /// Any other white space.
    Space,
    Other,
}

impl Kind {
    fn of(character: char) -> Self {
        match character.general_category_group() {
            GeneralCategoryGroup::Letter => Self::Letter,
            GeneralCategoryGroup::Number => Self::Number,
            _ if matches!(character, '\r' | '\n') => Self::Newline,
            _ if character.is_whitespace() => Self::Space,
            _ => Self::Other,
        }
    }

    const fn is_white(self) -> bool {
        matches!(self, Self::Newline | Self::Space)
    }
}

/// The pieces of `text`, in order; together they are all of it.
pub(crate) fn pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let mut unread = rest.chars();
        let first = unread.next()?;
        let after = unread.as_str();
        let (_, left) = after.split_at(length_after(first, after));
        let piece = &rest[..rest.len() - left.len()];
        rest = left;
        Some(piece)
    })
}

/// How many bytes of `after`, the text after `first`, are in its piece.
fn length_after(first: char, after: &str) -> usize {
    if let Some(length) = ending_length(first, after) {
        return length;
    }
    let next = after.chars().next().map(Kind::of);
    match (Kind::of(first), next) {
        (Kind::Number, _) => 0,
        (Kind::Letter, _) | (Kind::Space | Kind::Other, Some(Kind::Letter)) => {
            run(after, |kind| kind == Kind::Letter)
        }
        (Kind::Other, _) => symbols_length(after),
        (Kind::Space, Some(Kind::Other)) if first == ' ' => symbols_length(after),
        (Kind::Space, _) => newlines_length(after).unwrap_or_else(|| spaces_length(after)),
        (Kind::Newline, _) => newlines_length(after).unwrap_or(0),
    }
}

/// The bytes of the word's ending `after` starts with, if `first` is the
/// apostrophe before one.
fn ending_length(first: char, after: &str) -> Option<usize> {
    let length = |ending: &str| {
        let mut rest = after.chars();
        let is_there = ending.chars().all(|letter| rest.next().map(lowercase) == Some(letter));
        is_there.then(|| after.len() - rest.as_str().len())
    };
    if first == '\'' { ENDINGS.into_iter().find_map(length) } else { None }
}

/// The small letter `letter` matches whatever its case. That is Unicode's
/// folding, by which the long s is an s.
const fn lowercase(letter: char) -> char {
    match letter {
        'ſ' => 's',
        _ => letter.to_ascii_lowercase(),
    }
}

/// The bytes at the start of `text` whose characters are all of a kind that
/// `belongs`.
fn run(text: &str, belongs: impl Fn(Kind) -> bool) -> usize {
    text.find(|character| !belongs(Kind::of(character))).unwrap_or(text.len())
}

/// The bytes of the symbols `text` starts with and the newlines after them.
fn symbols_length(text: &str) -> usize {
    let symbols = run(text, |kind| kind == Kind::Other);
    symbols + run(&text[symbols..], |kind| kind == Kind::Newline)
}

/// The bytes up to the last newline of the white space `text` starts with, if
/// it has one.
fn newlines_length(text: &str) -> Option<usize> {
    let white = &text[..run(text, Kind::is_white)];
    white.rfind(['\r', '\n']).map(|last| last + 1)
}

/// The bytes of the white space `text` starts with, but for its last character
/// where something follows: that one may start the next piece.
fn spaces_length(text: &str) -> usize {
    let (white, rest) = text.split_at(run(text, Kind::is_white));
    let last = white.chars().next_back().filter(|_| !rest.is_empty());
    white.len() - last.map_or(0, char::len_utf8)
}
