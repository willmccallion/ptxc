//! `Dialogue`: messages and the replies a model writes to them.

use super::conversation::Conversation;
use super::reply::write_reply;
use super::sampler::Sampler;
use super::template::{ChatMl, Thinking};
use super::transcript::Transcript;
use crate::ui;
use anyhow::Context;
use ptxc_core::{HostTensor, TokenId};
use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

/// What the model reads before it gives its next logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reading<'t> {
    /// These tokens, as all there is.
    Whole(&'t [TokenId]),
    /// One more.
    Next(TokenId),
}

/// A conversation, and how the model takes part in it.
#[derive(Debug)]
pub(super) struct Dialogue<'t> {
    pub(super) conversation: Conversation,
    pub(super) template: ChatMl<'t>,
    pub(super) thinking: Thinking,
    pub(super) sampler: Sampler,
}

impl Dialogue<'_> {
    /// Writes the reply to `message` to `out` as it comes, and remembers
    /// both. `logits` reads tokens and gives the logits after the last.
    pub(super) fn answer(
        &mut self,
        message: String,
        out: impl Write,
        mut logits: impl FnMut(Reading<'_>) -> anyhow::Result<HostTensor>,
    ) -> anyhow::Result<()> {
        let prompt = self.conversation.prompt(&self.template, &message, self.thinking);
        let Some(prompt) = prompt else {
            ui::warning("the message is too long for the context, which --context sizes");
            return Ok(());
        };
        let asked = Instant::now();
        let first = self.sampler.next(&logits(Reading::Whole(&prompt))?)?;
        let first_came = Instant::now();
        let mut transcript = Transcript::new(&self.template, out);
        let room = self.conversation.room_after(&prompt);
        let written = write_reply(first, room, &mut transcript, |token| {
            self.sampler.next(&logits(Reading::Next(token))?)
        })?;
        let writing = first_came.elapsed();
        self.conversation.add(message, transcript.finish()?);
        if let Some(cause) = written.ending.cut_short() {
            ui::warning(cause);
        }
        ui::stat("First token", &format!("{:.1?}", first_came.duration_since(asked)));
        ui::stat("Then", &format!("{:.0} tokens/s", per_second(written.read, writing)));
        Ok(())
    }
}

/// Has `answer` reply to each line of `input` that says something, with a
/// mark on `screen` before each.
pub(super) fn converse(
    input: impl BufRead,
    mut screen: impl Write,
    mut answer: impl FnMut(String) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    write!(screen, "{}", ui::prompt())?;
    for line in input.lines() {
        let message = line.context("reading a message")?;
        if !message.trim().is_empty() {
            answer(message)?;
        }
        write!(screen, "{}", ui::prompt())?;
    }
    Ok(writeln!(screen)?)
}

/// How many of `tokens` each second of `taken` had.
fn per_second(tokens: usize, taken: Duration) -> f64 {
    u32::try_from(tokens).map_or(f64::INFINITY, f64::from) / taken.as_secs_f64()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::fixtures::{greedy, logits_for, small_tokenizer, text};
    use super::{Dialogue, Reading, converse, per_second};
    use crate::commands::chat::conversation::Conversation;
    use crate::commands::chat::template::{ChatMl, Thinking};
    use ptxc_core::TokenId;
    use std::time::Duration;

    #[test]
    fn a_reply_is_read_back_token_by_token_and_remembered_for_the_next() {
        let tokenizer = small_tokenizer();
        let end = tokenizer.added_token("<|im_end|>").unwrap();
        let script: Vec<TokenId> = tokenizer.encode("Hi Ada").into_iter().chain([end]).collect();
        let mut dialogue = Dialogue {
            conversation: Conversation::new(None, 4096),
            template: ChatMl::of(&tokenizer).unwrap(),
            thinking: Thinking::Allowed,
            sampler: greedy(),
        };
        let (mut out, mut prompts, mut read) = (Vec::new(), Vec::new(), Vec::new());

        for message in ["I am Ada.", "Who?"] {
            let mut coming = script.iter();
            dialogue
                .answer(message.to_owned(), &mut out, |reading| {
                    match reading {
                        Reading::Whole(tokens) => prompts.push(text(&tokenizer, tokens)),
                        Reading::Next(token) => read.push(token),
                    }
                    Ok(logits_for(*coming.next().unwrap()))
                })
                .unwrap();
        }

        assert_eq!(String::from_utf8(out).unwrap(), "Hi Ada\nHi Ada\n");
        assert_eq!(read, [&script[..script.len() - 1]; 2].concat());
        let first = "<|im_start|>user\nI am Ada.<|im_end|>\n<|im_start|>assistant\n";
        let second = format!(
            "{first}Hi Ada<|im_end|>\n<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(prompts, [first, &second]);
    }

    #[test]
    fn a_message_longer_than_the_context_is_not_read() {
        let tokenizer = small_tokenizer();
        let mut dialogue = Dialogue {
            conversation: Conversation::new(None, 600),
            template: ChatMl::of(&tokenizer).unwrap(),
            thinking: Thinking::Allowed,
            sampler: greedy(),
        };
        let mut out = Vec::new();

        let answered =
            dialogue.answer("1 ".repeat(100), &mut out, |_| anyhow::bail!("the model was asked"));

        assert!(answered.is_ok());
        assert_eq!(String::from_utf8(out).unwrap(), "");
    }

    #[test]
    fn blank_lines_are_not_messages_and_each_line_gets_a_mark() {
        let (mut screen, mut messages) = (Vec::new(), Vec::new());

        converse(&b"one\n \n\ntwo\n"[..], &mut screen, |message| {
            messages.push(message);
            Ok(())
        })
        .unwrap();

        assert_eq!(messages, ["one", "two"]);
        assert_eq!(String::from_utf8(screen).unwrap().matches('>').count(), 5);
    }

    #[test]
    fn a_rate_is_tokens_over_seconds() {
        assert!((per_second(10, Duration::from_millis(500)) - 20.0).abs() < 1e-9);
    }
}
