//! Tokens to text as they come.

use crate::{cases, small};
use ptxc_core::TokenId;
use ptxc_tokenizer::{TextStream, Tokenizer, TokenizerError};

/// What each of `tokens` finishes, and what is left at the end.
fn streamed(tokenizer: &Tokenizer, tokens: &[TokenId]) -> Vec<String> {
    let mut stream = TextStream::new(tokenizer);
    let mut texts: Vec<_> = tokens.iter().map(|&token| stream.push(token).unwrap()).collect();
    texts.push(stream.finish());
    texts
}

#[test]
fn streamed_text_is_what_hugging_face_s_tokenizer_decodes() {
    let (tokenizer, cases) = (small(), cases());
    for case in cases.decoded {
        let tokens: Vec<_> = case.tokens.into_iter().map(TokenId::new).collect();
        assert_eq!(streamed(&tokenizer, &tokens).concat(), case.text);
    }
}

#[test]
fn a_character_comes_with_the_last_of_its_tokens() {
    let tokenizer = small();
    let tokens = tokenizer.encode("a😀b");

    let texts = streamed(&tokenizer, &tokens);

    let come: Vec<_> = texts.iter().filter(|text| !text.is_empty()).collect();
    assert_eq!(come, ["a", "😀", "b"]);
    assert_eq!(texts.len(), tokens.len() + 1);
    assert!(tokens.len() > 3, "the emoji is one token");
}

#[test]
fn a_character_that_never_ends_is_replaced_when_the_tokens_do() {
    let tokenizer = small();
    let tokens = tokenizer.encode("é😀");

    let texts = streamed(&tokenizer, &tokens[..tokens.len() - 1]);

    assert_eq!(texts.concat(), "é\u{FFFD}");
    assert_eq!(texts.last().unwrap(), "\u{FFFD}");
}

#[test]
fn a_token_outside_the_vocabulary_is_an_error() {
    let tokenizer = small();
    for number in [-1, 1_000_000] {
        let token = TokenId::new(number);
        let error = TextStream::new(&tokenizer).push(token).unwrap_err();
        assert!(matches!(error, TokenizerError::NoToken(missing) if missing == token));
    }
}
