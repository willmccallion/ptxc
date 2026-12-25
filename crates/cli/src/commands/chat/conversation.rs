//! `Conversation`: what has been said, and the prompt it makes.

use super::template::{ChatMl, Role, Thinking};
use ptxc_core::TokenId;

/// The positions of the context a prompt leaves for its reply.
const REPLY_ROOM: usize = 512;

/// A message and what the model answered.
#[derive(Debug)]
struct Exchange {
    message: String,
    /// Without the thoughts before it, as Qwen3's template leaves them out.
    answer: String,
}

/// A conversation, in a context of so many tokens.
#[derive(Debug)]
pub(super) struct Conversation {
    system: Option<String>,
    past: Vec<Exchange>,
    context: usize,
}

impl Conversation {
    pub(super) const fn new(system: Option<String>, context: usize) -> Self {
        Self { system, past: Vec::new(), context }
    }

    /// Adds an exchange that has been.
    pub(super) fn add(&mut self, message: String, answer: String) {
        self.past.push(Exchange { message, answer });
    }

    /// The positions `prompt` leaves in the context.
    pub(super) const fn room_after(&self, prompt: &[TokenId]) -> usize {
        self.context.saturating_sub(prompt.len())
    }

    /// The conversation so far and `message`, up to where the model replies.
    /// The oldest exchanges are forgotten for as long as it leaves too little
    /// room for a reply; `None` if it does with none left.
    pub(super) fn prompt(
        &mut self,
        template: &ChatMl<'_>,
        message: &str,
        thinking: Thinking,
    ) -> Option<Vec<TokenId>> {
        let opening: Vec<TokenId> =
            self.system.iter().flat_map(|system| template.turn(Role::System, system)).collect();
        let mut asking = template.turn(Role::User, message);
        asking.extend(template.reply_opening(thinking));
        let mut past: Vec<Vec<TokenId>> =
            self.past.iter().map(|exchange| exchange.turns(template)).collect();
        let room = self.context.checked_sub(REPLY_ROOM + opening.len() + asking.len())?;
        let forgotten = first_fitting(&past, room);
        let _ = self.past.drain(..forgotten);
        let _ = past.drain(..forgotten);
        Some([opening, past.concat(), asking].concat())
    }
}

impl Exchange {
    fn turns(&self, template: &ChatMl<'_>) -> Vec<TokenId> {
        let mut tokens = template.turn(Role::User, &self.message);
        tokens.extend(template.turn(Role::Assistant, &self.answer));
        tokens
    }
}

/// The first of `past` from which on all of it is no more than `room` tokens.
fn first_fitting(past: &[Vec<TokenId>], room: usize) -> usize {
    let mut left = room;
    let fitting = past.iter().rev().take_while(|exchange| {
        let after = left.checked_sub(exchange.len());
        left = after.unwrap_or(left);
        after.is_some()
    });
    past.len() - fitting.count()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::fixtures::{small_tokenizer, text};
    use super::super::template::{ChatMl, Role, Thinking};
    use super::{Conversation, REPLY_ROOM};
    use ptxc_core::TokenId;
    use ptxc_tokenizer::Tokenizer;
    use serde::Deserialize;

    /// A conversation of three exchanges in a context of `context` tokens.
    fn long(context: usize) -> Conversation {
        let mut conversation = Conversation::new(Some("Be brief.".to_owned()), context);
        for (message, answer) in [("One?", "1"), ("Two?", "2"), ("Three?", "3")] {
            conversation.add(message.to_owned(), answer.to_owned());
        }
        conversation
    }

    /// The text of the prompt that `message` makes in `conversation`.
    fn prompted(
        conversation: &mut Conversation,
        tokenizer: &Tokenizer,
        message: &str,
    ) -> Option<String> {
        let template = ChatMl::of(tokenizer).unwrap();
        let prompt = conversation.prompt(&template, message, Thinking::Allowed)?;
        Some(text(tokenizer, &prompt))
    }

    /// A conversation up to a reply, and the small tokenizer's tokens for it
    /// as Qwen3's chat template writes it, from `ptxc-baselines
    /// tokenizer-golden`.
    #[derive(Deserialize)]
    struct Golden {
        messages: Vec<Message>,
        thinking: bool,
        tokens: Vec<i64>,
    }

    #[derive(Deserialize)]
    struct Message {
        role: String,
        content: String,
    }

    impl Golden {
        /// The conversation before its last message, and that message.
        fn split(self) -> (Conversation, String) {
            let mut contents = Vec::new();
            let mut system = None;
            for Message { role, content } in self.messages {
                match role.as_str() {
                    "system" => system = Some(content),
                    _ => contents.push(content),
                }
            }
            let asked = contents.pop().unwrap();
            let mut conversation = Conversation::new(system, 4096);
            for [message, answer] in contents.as_chunks().0 {
                conversation.add(message.clone(), answer.clone());
            }
            (conversation, asked)
        }
    }

    #[test]
    fn a_prompt_has_the_tokens_of_qwen3s_own_chat_template() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();
        let json = include_str!("../../../tests/golden/conversations.json");
        let cases: Vec<Golden> = serde_json::from_str(json).unwrap();
        assert!(!cases.is_empty());

        for case in cases {
            let expected: Vec<TokenId> = case.tokens.iter().copied().map(TokenId::new).collect();
            let thinking = if case.thinking { Thinking::Allowed } else { Thinking::Skipped };
            let (mut conversation, asked) = case.split();

            assert_eq!(conversation.prompt(&template, &asked, thinking).unwrap(), expected);
        }
    }

    /// As Qwen3's chat template writes it.
    const WHOLE: &str = "\
<|im_start|>system
Be brief.<|im_end|>
<|im_start|>user
One?<|im_end|>
<|im_start|>assistant
1<|im_end|>
<|im_start|>user
Two?<|im_end|>
<|im_start|>assistant
2<|im_end|>
<|im_start|>user
Three?<|im_end|>
<|im_start|>assistant
3<|im_end|>
<|im_start|>user
Four?<|im_end|>
<|im_start|>assistant
";

    #[test]
    fn a_prompt_is_everything_said_and_the_start_of_a_reply() {
        let tokenizer = small_tokenizer();

        assert_eq!(prompted(&mut long(4096), &tokenizer, "Four?").unwrap(), WHOLE);
    }

    #[test]
    fn the_oldest_exchanges_are_forgotten_for_a_reply_to_have_room() {
        let tokenizer = small_tokenizer();
        let template = ChatMl::of(&tokenizer).unwrap();
        let whole = long(4096).prompt(&template, "Four?", Thinking::Allowed).unwrap().len();
        let first = [template.turn(Role::User, "One?"), template.turn(Role::Assistant, "1")];
        let first = first.concat().len();
        let without_first = WHOLE
            .replace("<|im_start|>user\nOne?<|im_end|>\n<|im_start|>assistant\n1<|im_end|>\n", "");

        let fitting = |context: usize| prompted(&mut long(context), &tokenizer, "Four?");

        assert_eq!(fitting(REPLY_ROOM + whole).unwrap(), WHOLE);
        assert_eq!(fitting(REPLY_ROOM + whole - 1).unwrap(), without_first);
        assert_eq!(fitting(REPLY_ROOM + whole - first).unwrap(), without_first);
        assert!(!fitting(REPLY_ROOM + whole - first - 1).unwrap().contains("Two?"));
    }

    #[test]
    fn what_is_forgotten_stays_so() {
        let tokenizer = small_tokenizer();
        let mut conversation = long(REPLY_ROOM + 100);
        let long_message = "9".repeat(60);

        let squeezed = prompted(&mut conversation, &tokenizer, &long_message).unwrap();
        let after = prompted(&mut conversation, &tokenizer, "Four?").unwrap();

        assert!(!squeezed.contains("One?"), "{squeezed}");
        assert!(!after.contains("One?"), "{after}");
    }

    #[test]
    fn a_message_no_reply_has_room_after_makes_no_prompt_and_forgets_nothing() {
        let tokenizer = small_tokenizer();
        let mut conversation = long(REPLY_ROOM + 200);

        let too_long = prompted(&mut conversation, &tokenizer, &"9".repeat(300));

        assert_eq!(too_long, None);
        assert_eq!(prompted(&mut conversation, &tokenizer, "Four?").unwrap(), WHOLE);
    }

    #[test]
    fn a_prompt_leaves_the_rest_of_the_context() {
        let tokenizer = small_tokenizer();
        let conversation = Conversation::new(None, 10);

        assert_eq!(conversation.room_after(&tokenizer.encode("1234")), 6);
    }
}
