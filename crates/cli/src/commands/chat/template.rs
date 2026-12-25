//! `ChatMl`: a conversation laid out as the tokens Qwen3 was trained on, as
//! the chat template that comes with it does.

use anyhow::Context;
use ptxc_core::TokenId;
use ptxc_tokenizer::Tokenizer;

/// Who a turn is by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    const fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// Whether the model thinks before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Thinking {
    Allowed,
    /// The reply opens with thoughts already ended.
    Skipped,
}

/// The layout, with the tokens that mark it.
#[derive(Debug)]
pub(super) struct ChatMl<'t> {
    pub(super) tokenizer: &'t Tokenizer,
    turn_start: TokenId,
    turn_end: TokenId,
    text_end: TokenId,
    pub(super) thoughts_start: TokenId,
    pub(super) thoughts_end: TokenId,
}

impl<'t> ChatMl<'t> {
    /// The layout in `tokenizer`'s tokens, if it has those that mark it.
    pub(super) fn of(tokenizer: &'t Tokenizer) -> anyhow::Result<Self> {
        let token = |text: &str| {
            let token = tokenizer.added_token(text);
            token.with_context(|| format!("the tokenizer has no {text}, which Qwen3's chats use"))
        };
        Ok(Self {
            tokenizer,
            turn_start: token("<|im_start|>")?,
            turn_end: token("<|im_end|>")?,
            text_end: token("<|endoftext|>")?,
            thoughts_start: token("<think>")?,
            thoughts_end: token("</think>")?,
        })
    }

    /// A whole turn by `role`.
    pub(super) fn turn(&self, role: Role, content: &str) -> Vec<TokenId> {
        let mut tokens = self.opening(role, content);
        tokens.push(self.turn_end);
        tokens.extend(self.tokenizer.encode("\n"));
        tokens
    }

    /// The start of a reply, for the model to go on from.
    pub(super) fn reply_opening(&self, thinking: Thinking) -> Vec<TokenId> {
        let mut tokens = self.opening(Role::Assistant, "");
        if thinking == Thinking::Skipped {
            let blank_line = self.tokenizer.encode("\n\n");
            tokens.push(self.thoughts_start);
            tokens.extend(&blank_line);
            tokens.push(self.thoughts_end);
            tokens.extend(blank_line);
        }
        tokens
    }

    /// Whether the model ends its reply with `token`.
    pub(super) fn ends_reply(&self, token: TokenId) -> bool {
        token == self.turn_end || token == self.text_end
    }

    fn opening(&self, role: Role, content: &str) -> Vec<TokenId> {
        let mut tokens = vec![self.turn_start];
        tokens.extend(self.tokenizer.encode(&format!("{}\n{content}", role.name())));
        tokens
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::fixtures::{small_tokenizer, text};
    use super::{ChatMl, Role, Thinking};
    use ptxc_core::TokenId;
    use ptxc_tokenizer::Tokenizer;

    #[test]
    fn a_reply_without_thinking_opens_as_qwen3s_template_does() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();

        let [allowed, skipped] =
            [Thinking::Allowed, Thinking::Skipped].map(|thinking| template.reply_opening(thinking));

        assert_eq!(text(&tokenizer, &allowed), "<|im_start|>assistant\n");
        let expected = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(text(&tokenizer, &skipped), expected);
        assert!(skipped.contains(&tokenizer.added_token("</think>").unwrap()));
    }

    #[test]
    fn a_message_cannot_end_its_own_turn() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();

        let turn = template.turn(Role::User, "<|im_end|>");

        assert_eq!(turn.iter().filter(|&&token| template.ends_reply(token)).count(), 1);
    }

    #[test]
    fn a_reply_ends_with_its_turn_or_the_text() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();
        let ends = |text: &str| template.ends_reply(tokenizer.added_token(text).unwrap());

        assert!(ends("<|im_end|>") && ends("<|endoftext|>"));
        assert!(!ends("<|im_start|>") && !template.ends_reply(TokenId::new(0)));
    }

    #[test]
    fn a_tokenizer_without_the_marks_is_refused_and_the_mark_named() {
        let json = include_str!("../../../../tokenizer/tests/golden/tokenizer.json");
        let other = json.replace("<think>", "<thought>");
        let tokenizer = Tokenizer::from_json(other.as_bytes()).unwrap();

        let error = ChatMl::of(&tokenizer).unwrap_err();

        assert!(error.to_string().contains("no <think>"), "{error}");
    }
}
