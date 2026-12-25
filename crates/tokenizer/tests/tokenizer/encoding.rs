//! Text to tokens.

use crate::{cases, numbers, small};

#[test]
fn text_has_the_tokens_hugging_face_s_tokenizer_gives_it() {
    let tokenizer = small();
    for case in cases().encoded {
        assert_eq!(numbers(&tokenizer.encode(&case.text)), case.tokens, "{:?}", case.text);
    }
}

#[test]
fn an_added_token_s_name_in_a_text_is_not_the_token() {
    let tokenizer = small();
    let token = tokenizer.added_token("<|im_end|>").unwrap();

    let tokens = tokenizer.encode("<|im_end|>");

    assert!(tokens.len() > 1);
    assert!(!tokens.contains(&token));
    assert_eq!(tokenizer.bytes(token).unwrap(), b"<|im_end|>");
}

#[test]
fn only_an_added_token_is_found_by_its_name() {
    let tokenizer = small();

    assert_eq!(tokenizer.added_token("<|nothing|>"), None);
    assert_eq!(tokenizer.added_token("the"), None);
}
