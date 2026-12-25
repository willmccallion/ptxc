//! The whole of Qwen3's tokenizer on WikiText-2's test split.

use crate::{numbers, parsed};
use ptxc_tokenizer::{TextStream, Tokenizer};
use std::path::Path;

#[test]
#[ignore = "needs Qwen3's tokenizer: uv run --project baselines ptxc-baselines tokenizer"]
fn wikitext_2_has_the_tokens_hugging_face_s_tokenizer_gives_it_and_is_read_back_from_them() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/tokenizers/qwen3");
    let read = |name: &str| std::fs::read_to_string(directory.join(name)).unwrap();
    let tokenizer = Tokenizer::from_json(read("tokenizer.json").as_bytes()).unwrap();
    let text = read("wikitext-2-test.txt");

    let tokens = tokenizer.encode(&text);

    assert_eq!(numbers(&tokens), parsed::<Vec<i64>>(&read("wikitext-2-test.tokens.json")));
    let mut stream = TextStream::new(&tokenizer);
    let come: String = tokens.iter().map(|&token| stream.push(token).unwrap()).collect();
    assert!(come + &stream.finish() == text, "the tokens stand for another text");
}
