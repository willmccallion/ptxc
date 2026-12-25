//! The requests ptxc and the engines it is compared with are timed on, as
//! `ptxc-baselines bench-generation` makes them (D158): a prompt is timed
//! by the requests for one token after it, and a token by how much longer
//! the requests for many more take.

use crate::timing::Series;
use ptxc_core::{Dim, Microseconds, TokenId};
use std::ops::Range;

/// The prompts' lengths.
pub(super) const PROMPTS: [Dim; 3] = [Dim::new(128), Dim::new(512), Dim::new(2048)];

/// The tokens timed after each prompt, past the first.
pub(super) const NEW_TOKENS: u16 = 256;

/// The seeds of the timed prompts, each asked for one token and then for
/// many. A long reply averages its tokens, so few are needed.
const TIMED: Range<i64> = 0..10;

/// The seeds of the warmup's prompts.
const WARMUP: Range<i64> = 10..12;

/// A prompt, and how many tokens to write after it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Request {
    pub(super) prompt: Vec<TokenId>,
    pub(super) new_tokens: usize,
}

/// The tokens written after a prompt, and the time from the request to the
/// last of them.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Reply {
    pub(super) tokens: Vec<TokenId>,
    pub(super) time: Microseconds,
}

/// How long prompts of one length take to read, and tokens after them to
/// write, with the GPU's state around the requests.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Timed<S> {
    pub(super) prompt: Series,
    pub(super) token: Series,
    pub(super) before: S,
    pub(super) after: S,
    /// Whether each prompt gave the same first token both times.
    pub(super) is_repeatable: bool,
}

impl Request {
    /// The request for one token after the prompt of `length` for `seed`.
    fn first(length: Dim, seed: i64) -> Self {
        Self { prompt: prompt(length, seed), new_tokens: 1 }
    }

    /// The request for that token and the timed ones after it.
    fn whole(length: Dim, seed: i64) -> Self {
        Self { new_tokens: 1 + usize::from(NEW_TOKENS), ..Self::first(length, seed) }
    }
}

/// `length` token ids of Qwen3's vocabulary, from the first on others for
/// each seed used here, so that no cache holds the start of the next prompt.
fn prompt(length: Dim, seed: i64) -> Vec<TokenId> {
    (0_i64..)
        .zip(0..length.get())
        .map(|(position, _)| {
            TokenId::new(1000 + (position * 7919 + seed * 104_729).rem_euclid(100_000))
        })
        .collect()
}

/// Times prompts of `length` with `reply`, after a warmup, with the GPU's
/// state `read` just before and just after.
pub(super) fn time_requests<S, E>(
    length: Dim,
    mut reply: impl FnMut(&Request) -> Result<Reply, E>,
    mut read: impl FnMut() -> Result<S, E>,
) -> Result<Timed<S>, E> {
    for seed in WARMUP {
        let _whole = reply(&Request::whole(length, seed))?;
        let _first = reply(&Request::first(length, seed))?;
    }
    let before = read()?;
    let firsts = TIMED
        .map(|seed| reply(&Request::first(length, seed)))
        .collect::<Result<Vec<Reply>, E>>()?;
    let wholes = TIMED
        .map(|seed| reply(&Request::whole(length, seed)))
        .collect::<Result<Vec<Reply>, E>>()?;
    let after = read()?;
    let is_repeatable =
        firsts.iter().zip(&wholes).all(|(first, whole)| whole.tokens.starts_with(&first.tokens));
    let prompt = series(firsts.iter().map(|reply| reply.time));
    let token = token_times(&prompt, wholes.iter().map(|reply| reply.time));
    Ok(Timed { prompt, token, before, after, is_repeatable })
}

/// The time of each token past the first in replies that took `wholes`,
/// where the first alone took the median of `prompt`.
fn token_times(prompt: &Series, wholes: impl Iterator<Item = Microseconds>) -> Series {
    let first = prompt.summary().map_or(0.0, |summary| summary.median.get());
    series(wholes.map(|whole| Microseconds::new((whole.get() - first) / f64::from(NEW_TOKENS))))
}

/// A series of `samples`, each of one request.
fn series(samples: impl Iterator<Item = Microseconds>) -> Series {
    Series { samples: samples.collect(), batch: 1 }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{NEW_TOKENS, PROMPTS, Reply, Request, Timed, prompt, time_requests};
    use ptxc_core::{Dim, Microseconds, TokenId};
    use std::collections::HashSet;

    /// An engine that reads a prompt in 10 ms and writes each further token
    /// in 5, `first_token` the first of its reply to a request.
    fn timed(first_token: impl Fn(&Request) -> i64) -> (Vec<Request>, Timed<usize>) {
        let asked = std::cell::RefCell::new(Vec::new());
        let reply = |request: &Request| {
            asked.borrow_mut().push(request.clone());
            let further = u32::try_from(request.new_tokens - 1).unwrap();
            let mut tokens = vec![TokenId::new(first_token(request))];
            tokens.resize(request.new_tokens, TokenId::new(0));
            let time = Microseconds::new(5000.0f64.mul_add(f64::from(further), 10_000.0));
            Ok::<Reply, String>(Reply { tokens, time })
        };
        let timed = time_requests(Dim::new(128), reply, || Ok(asked.borrow().len())).unwrap();
        (asked.into_inner(), timed)
    }

    #[test]
    fn a_prompt_is_as_long_as_asked_in_the_vocabulary_and_as_the_baselines_make_it() {
        for length in PROMPTS {
            for seed in 0..12 {
                let tokens = prompt(length, seed);
                assert_eq!(u64::try_from(tokens.len()).unwrap(), length.get());
                assert!(tokens.iter().all(|token| (0..151_643).contains(&token.get())));
            }
        }
        // `generation.prompt_ids(4, 3)`.
        let ids: Vec<i64> = prompt(Dim::new(4), 3).iter().map(|token| token.get()).collect();
        assert_eq!(ids, [15_187, 23_106, 31_025, 38_944]);
    }

    #[test]
    fn a_prompt_takes_its_request_for_one_token_and_a_token_a_share_of_the_rest() {
        let (_, timed) = timed(|_| 7);

        assert_eq!(timed.prompt.samples, [Microseconds::new(10_000.0); 10]);
        assert_eq!(timed.token.samples, [Microseconds::new(5000.0); 10]);
        assert_eq!((timed.prompt.batch, timed.token.batch), (1, 1));
        assert!(timed.is_repeatable);
    }

    #[test]
    fn the_gpu_s_state_is_read_around_the_timed_requests_and_not_the_warmup() {
        let (asked, timed) = timed(|_| 7);

        assert_eq!((timed.before, timed.after, asked.len()), (4, 24, 24));
        let (warmup, measured) = asked.split_at(timed.before);
        let first_tokens = |requests: &[Request]| -> HashSet<TokenId> {
            requests.iter().map(|request| request.prompt[0]).collect()
        };
        assert_eq!(first_tokens(warmup).len(), 2);
        assert_eq!(first_tokens(measured).len(), 10);
        assert!(first_tokens(warmup).is_disjoint(&first_tokens(measured)));
        let new_tokens: Vec<usize> = measured.iter().map(|request| request.new_tokens).collect();
        assert_eq!(new_tokens, [[1; 10], [1 + usize::from(NEW_TOKENS); 10]].concat());
    }

    #[test]
    fn no_timed_request_follows_one_with_the_same_prompt() {
        let (asked, timed) = timed(|_| 7);

        let measured = &asked[timed.before - 1..];
        assert!(measured.windows(2).all(|pair| pair[0].prompt[0] != pair[1].prompt[0]));
    }

    #[test]
    fn a_prompt_that_gives_another_first_token_the_second_time_is_not_repeatable() {
        let (_, timed) = timed(|request| i64::from(request.new_tokens > 1));

        assert!(!timed.is_repeatable);
    }

    #[test]
    fn a_failed_request_stops_the_timing() {
        let failed = time_requests(Dim::new(128), |_| Err("out of memory"), || Ok(()));

        assert_eq!(failed, Err("out of memory"));
    }
}
