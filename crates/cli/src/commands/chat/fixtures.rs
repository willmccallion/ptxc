//! What the chat's tests share.

#![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

use super::sampler::Sampler;
use ptxc_core::{HostTensor, Rng, TokenId};

use ptxc_tokenizer::Tokenizer;
use std::num::NonZeroUsize;

/// The first merges of Qwen3's tokenizer, and all its added tokens.
pub(super) fn small_tokenizer() -> Tokenizer {
    let json = include_str!("../../../../tokenizer/tests/golden/tokenizer.json");
    Tokenizer::from_json(json.as_bytes()).unwrap()
}

/// What `tokens` are written as.
pub(super) fn text(tokenizer: &Tokenizer, tokens: &[TokenId]) -> String {
    let bytes = tokens.iter().flat_map(|&token| tokenizer.bytes(token).unwrap()).copied();
    String::from_utf8(bytes.collect()).unwrap()
}

/// Logits by which `token` is the likeliest.
pub(super) fn logits_for(token: TokenId) -> HostTensor {
    let mut scores = vec![0.0_f32; usize::try_from(token.get()).unwrap()];
    scores.extend([1.0, 0.0]);
    HostTensor::vector(scores.into())
}

/// Takes the likeliest token each time.
pub(super) fn greedy() -> Sampler {
    Sampler {
        temperature: "1".parse().unwrap(),
        top_k: NonZeroUsize::MIN,
        top_p: "1".parse().unwrap(),
        rng: Rng::new(0),
    }
}
