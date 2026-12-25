//! What a `tokenizer.json` must be for ptxc to read it.

use crate::{SMALL, parsed};
use ptxc_tokenizer::{Tokenizer, TokenizerError};
use serde_json::{Value, json};

/// The error in reading the small tokenizer once `change` has been at it.
fn error_after(change: impl FnOnce(&mut Value)) -> TokenizerError {
    let mut file = parsed(SMALL);
    change(&mut file);
    Tokenizer::from_json(file.to_string().as_bytes()).unwrap_err()
}

/// The error once the value at `pointer` is `value`.
fn error_with(pointer: &str, value: Value) -> TokenizerError {
    error_after(|file| *file.pointer_mut(pointer).unwrap() = value)
}

#[test]
fn a_part_of_another_kind_is_refused() {
    for (pointer, value) in [
        ("/normalizer/type", json!("NFKC")),
        ("/model/type", json!("Unigram")),
        ("/model/ignore_merges", json!(true)),
        ("/model/dropout", json!(0.1)),
        ("/model/continuing_subword_prefix", json!("##")),
        ("/model/end_of_word_suffix", json!("</w>")),
        ("/post_processor/type", json!("TemplateProcessing")),
        ("/decoder/type", json!("WordPiece")),
        ("/pre_tokenizer/pretokenizers/0/behavior", json!("Removed")),
        ("/pre_tokenizer/pretokenizers/0/invert", json!(true)),
        ("/pre_tokenizer/pretokenizers/1/add_prefix_space", json!(true)),
        ("/pre_tokenizer/pretokenizers/1/use_regex", json!(true)),
    ] {
        let error = error_with(pointer, value);
        assert!(matches!(error, TokenizerError::File(_)), "{pointer}: {error}");
    }
}

#[test]
fn an_affix_may_be_absent_or_empty() {
    for affix in [Value::Null, json!("")] {
        let mut file: Value = parsed(SMALL);
        file["model"]["end_of_word_suffix"] = affix;
        assert!(Tokenizer::from_json(file.to_string().as_bytes()).is_ok());
    }
}

#[test]
fn an_option_that_is_on_is_said_to_be_unsupported() {
    let error = error_with("/model/ignore_merges", json!(true));

    assert!(error.to_string().contains("on and not supported"), "{error}");
}

#[test]
fn another_pattern_is_refused_and_named() {
    let error = error_with("/pre_tokenizer/pretokenizers/0/pattern/Regex", json!("\\w+"));

    assert!(matches!(error, TokenizerError::Pattern(pattern) if pattern == "\\w+"));
}

#[test]
fn a_merge_of_tokens_the_vocabulary_lacks_is_refused() {
    let error = error_with("/model/merges/0", json!(["a", "nowhere"]));

    let TokenizerError::Merge(first, second) = error else { panic!("{error}") };
    assert_eq!((first.as_str(), second.as_str()), ("a", "nowhere"));
}

#[test]
fn a_token_not_written_in_characters_for_bytes_is_refused() {
    for written in ["a b", "\u{ad}", "\u{144}", "你"] {
        let error = error_after(|file| {
            let vocab = file["model"]["vocab"].as_object_mut().unwrap();
            let number = vocab.len();
            let _ = vocab.insert(written.to_owned(), json!(number));
        });
        assert!(matches!(&error, TokenizerError::Spelling(token) if token == written), "{error}");
    }
}

#[test]
fn a_byte_without_a_token_is_named() {
    let error = error_after(|file| {
        let vocab = file["model"]["vocab"].as_object_mut().unwrap();
        let number = vocab.remove("~").unwrap();
        let _ = vocab.insert("~~~~~~~".to_owned(), number);
    });

    assert!(matches!(error, TokenizerError::Byte(b'~')), "{error}");
}

#[test]
fn a_number_that_is_taken_or_past_the_tokens_is_refused() {
    let count = parsed::<Value>(SMALL)["model"]["vocab"].as_object().unwrap().len();
    for number in [json!(0), json!(-1), json!(count + 26)] {
        let error = error_with("/added_tokens/0/id", number.clone());
        let TokenizerError::Number(written, refused) = error else { panic!("{error}") };
        assert_eq!((written.as_str(), json!(refused)), ("<|endoftext|>", number));
    }
}
