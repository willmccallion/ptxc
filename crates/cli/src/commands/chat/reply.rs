//! A reply, token by token.

use super::transcript::Transcript;
use ptxc_core::TokenId;
use std::io::Write;

/// Why a reply stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ending {
    /// The model ended it.
    Finished,
    /// The context has no room for another token.
    ContextFull,
}

impl Ending {
    /// What cut the reply short, if something did.
    pub(super) const fn cut_short(self) -> Option<&'static str> {
        match self {
            Self::Finished => None,
            Self::ContextFull => Some("the context is full, so the reply stops here"),
        }
    }
}

/// A reply that has been written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Written {
    pub(super) ending: Ending,
    /// The tokens read back into the cache to write it.
    pub(super) read: usize,
}

/// Writes `first` and the tokens after it into `transcript` until the reply
/// ends, reading no more than `room` of them. `next` reads a token and picks
/// the one after it.
pub(super) fn write_reply(
    first: TokenId,
    room: usize,
    transcript: &mut Transcript<'_, impl Write>,
    mut next: impl FnMut(TokenId) -> anyhow::Result<TokenId>,
) -> anyhow::Result<Written> {
    let mut token = first;
    for read in 0..=room {
        if transcript.push(token)?.is_break() {
            return Ok(Written { ending: Ending::Finished, read });
        }
        if read < room {
            token = next(token)?;
        }
    }
    Ok(Written { ending: Ending::ContextFull, read: room })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::fixtures::small_tokenizer;
    use super::super::template::ChatMl;
    use super::super::transcript::Transcript;
    use super::{Ending, Written, write_reply};

    /// What is written of the reply `text` with `room` for so many tokens,
    /// and how that goes.
    fn written(text: &str, room: usize) -> (String, Written) {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();
        let mut coming = tokenizer.encode(text);
        coming.push(tokenizer.added_token("<|im_end|>").unwrap());
        let mut coming = coming.into_iter();
        let mut transcript = Transcript::new(&template, Vec::new());
        let first = coming.next().unwrap();

        let mut reads = 0;
        let written = write_reply(first, room, &mut transcript, |_| {
            reads += 1;
            Ok(coming.next().unwrap())
        })
        .unwrap();

        assert_eq!(reads, written.read);
        (transcript.finish().unwrap(), written)
    }

    #[test]
    fn a_reply_goes_on_until_the_model_ends_it() {
        assert_eq!(
            written("1234", 9),
            ("1234".into(), Written { ending: Ending::Finished, read: 4 })
        );
        assert_eq!(
            written("1234", 4),
            ("1234".into(), Written { ending: Ending::Finished, read: 4 })
        );
        assert_eq!(Ending::Finished.cut_short(), None);
    }

    #[test]
    fn a_reply_stops_where_the_context_does_with_the_last_token_written() {
        let full = |read| Written { ending: Ending::ContextFull, read };

        assert_eq!(written("1234", 3), ("1234".into(), full(3)));
        assert_eq!(written("1234", 2), ("123".into(), full(2)));
        assert_eq!(written("1234", 0), ("1".into(), full(0)));
        assert!(Ending::ContextFull.cut_short().unwrap().contains("context is full"));
    }
}
