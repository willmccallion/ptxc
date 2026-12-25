//! `Transcript`: a reply as its tokens come, shown and kept.

use super::template::ChatMl;
use crate::ui;
use ptxc_core::TokenId;
use ptxc_tokenizer::TextStream;
use std::io::Write;
use std::ops::ControlFlow;

/// The part of a reply being written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Thoughts,
    Answer,
}

/// A reply written to `out`, its thoughts dimmed.
#[derive(Debug)]
pub(super) struct Transcript<'t, W> {
    template: &'t ChatMl<'t>,
    text: TextStream<'t>,
    out: W,
    part: Part,
    answer: String,
}

impl<'t, W: Write> Transcript<'t, W> {
    pub(super) const fn new(template: &'t ChatMl<'t>, out: W) -> Self {
        let text = TextStream::new(template.tokenizer);
        Self { template, text, out, part: Part::Answer, answer: String::new() }
    }

    /// Writes what `token` adds, unless it ends the reply.
    pub(super) fn push(&mut self, token: TokenId) -> anyhow::Result<ControlFlow<()>> {
        if self.template.ends_reply(token) {
            return Ok(ControlFlow::Break(()));
        }
        if token == self.template.thoughts_start {
            self.part = Part::Thoughts;
        } else if token == self.template.thoughts_end {
            self.part = Part::Answer;
            writeln!(self.out)?;
        } else {
            let text = self.text.push(token)?;
            self.write(&text)?;
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Ends the reply's last line, and gives the answer without its thoughts.
    pub(super) fn finish(mut self) -> anyhow::Result<String> {
        let rest = std::mem::replace(&mut self.text, TextStream::new(self.template.tokenizer));
        self.write(&rest.finish())?;
        writeln!(self.out)?;
        Ok(self.answer)
    }

    fn write(&mut self, text: &str) -> anyhow::Result<()> {
        match self.part {
            Part::Thoughts => write!(self.out, "{}", ui::thought(text))?,
            Part::Answer => {
                let is_start = self.answer.is_empty();
                let text = if is_start { text.trim_start_matches('\n') } else { text };
                self.answer.push_str(text);
                write!(self.out, "{text}")?;
            }
        }
        Ok(self.out.flush()?)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::fixtures::small_tokenizer;
    use super::super::template::ChatMl;
    use super::Transcript;
    use ptxc_core::TokenId;
    use ptxc_tokenizer::Tokenizer;
    use std::ops::ControlFlow;

    /// `shown` without the styles a terminal gives it.
    fn plain(shown: &str) -> String {
        let mut parts = shown.split('\x1b');
        let first = parts.next().unwrap().to_owned();
        first + &parts.map(|part| part.split_once('m').unwrap().1).collect::<String>()
    }

    /// The answer kept of `tokens`, and what is shown of them.
    fn kept_and_shown(tokenizer: &Tokenizer, tokens: &[TokenId]) -> (String, String) {
        let template = ChatMl::of(tokenizer).unwrap();
        let mut shown = Vec::new();
        let mut transcript = Transcript::new(&template, &mut shown);
        for &token in tokens {
            assert_eq!(transcript.push(token).unwrap(), ControlFlow::Continue(()));
        }
        let answer = transcript.finish().unwrap();
        (answer, plain(&String::from_utf8(shown).unwrap()))
    }

    #[test]
    fn thoughts_are_shown_but_not_kept() {
        let tokenizer = small_tokenizer();
        let mark = |text: &str| tokenizer.added_token(text).unwrap();
        let mut tokens = vec![mark("<think>")];
        tokens.extend(tokenizer.encode("\nhmm\n"));
        tokens.push(mark("</think>"));
        tokens.extend(tokenizer.encode("\n\nYes.\n\nNo."));

        let (answer, shown) = kept_and_shown(&tokenizer, &tokens);

        assert_eq!(answer, "Yes.\n\nNo.");
        assert_eq!(shown, "\nhmm\n\nYes.\n\nNo.\n");
    }

    #[test]
    fn a_character_cut_off_is_kept_as_a_replacement() {
        let tokenizer = small_tokenizer();
        let tokens = tokenizer.encode("ok 😀");

        let (answer, shown) = kept_and_shown(&tokenizer, &tokens[..tokens.len() - 1]);

        assert_eq!(answer, "ok \u{FFFD}");
        assert_eq!(shown, "ok \u{FFFD}\n");
    }

    #[test]
    fn the_token_that_ends_a_reply_is_not_shown() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();
        let mut transcript = Transcript::new(&template, Vec::new());

        let ended = transcript.push(tokenizer.added_token("<|im_end|>").unwrap()).unwrap();

        assert_eq!(ended, ControlFlow::Break(()));
        assert_eq!(transcript.finish().unwrap(), "");
    }
}
