//! `Sampler`: which token comes next, drawn from the model's logits.

use anyhow::{Context, bail, ensure};
use ptxc_core::float::{Bf16, F16};
use ptxc_core::{HostTensor, Rng, TensorData, TokenId};
use std::num::NonZeroUsize;
use std::str::FromStr;

/// How far the likelier tokens are favoured: by which logits are divided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Temperature(f64);

/// The share of the probability that the tokens drawn from make up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TopP(f64);

/// A token and its logit.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scored {
    token: TokenId,
    logit: f32,
}

/// Draws tokens as Hugging Face's `generate` does: the logits over the
/// temperature, then only the `top_k` likeliest tokens, then only the
/// likeliest of those that make up `top_p`. With a `top_k` of 1 it takes the
/// likeliest token each time.
#[derive(Clone, Debug)]
pub(super) struct Sampler {
    pub(super) temperature: Temperature,
    pub(super) top_k: NonZeroUsize,
    pub(super) top_p: TopP,
    pub(super) rng: Rng,
}

impl Sampler {
    /// The token after those that gave `logits`.
    pub(super) fn next(&mut self, logits: &HostTensor) -> anyhow::Result<TokenId> {
        self.draw(&in_f32(logits)?).context("the model gave no logits")
    }

    /// The token after those that gave `logits`, one for each of the
    /// vocabulary, if there are any.
    fn draw(&mut self, logits: &[f32]) -> Option<TokenId> {
        let likeliest = likeliest(logits, self.top_k);
        let highest = f64::from(likeliest.first()?.logit);
        let weight =
            |scored: &Scored| ((f64::from(scored.logit) - highest) / self.temperature.0).exp();
        let mut weights: Vec<f64> = likeliest.iter().map(weight).collect();
        weights.truncate(nucleus(&weights, self.top_p));
        // `unit` is below 1, so this falls short of the last weight's end.
        let drawn = self.rng.unit() * weights.iter().sum::<f64>();
        Some(likeliest[weight_at(&weights, drawn)?].token)
    }
}

/// `logits`, which are floats, in f32.
fn in_f32(logits: &HostTensor) -> anyhow::Result<Vec<f32>> {
    Ok(match logits.data() {
        TensorData::F32(values) => values.clone(),
        TensorData::F16(values) => values.iter().copied().map(F16::to_f32).collect(),
        TensorData::Bf16(values) => values.iter().copied().map(Bf16::to_f32).collect(),
        _ => bail!("logits of type {} are not floats", logits.dtype().name()),
    })
}

/// The `count` tokens of the highest `logits`, from the highest down, and of
/// equal ones the first first.
fn likeliest(logits: &[f32], count: NonZeroUsize) -> Vec<Scored> {
    let mut kept: Vec<Scored> = Vec::new();
    for (number, &logit) in (0..).zip(logits) {
        let is_full = kept.len() == count.get();
        if is_full && kept.last().is_some_and(|least| logit <= least.logit) {
            continue;
        }
        let place = kept.partition_point(|scored| scored.logit >= logit);
        kept.insert(place, Scored { token: TokenId::new(number), logit });
        kept.truncate(count.get());
    }
    kept
}

/// How many of `weights`, from the greatest down, make up `share` of them
/// all: the fewest that do.
fn nucleus(weights: &[f64], share: TopP) -> usize {
    let enough = share.0 * weights.iter().sum::<f64>();
    let mut before = 0.0;
    let is_needed = |weight: &&f64| {
        let needed = before < enough;
        before += **weight;
        needed
    };
    weights.iter().take_while(is_needed).count()
}

/// Which of `weights`, laid end to end from 0, `point` falls in. Each holds
/// its start and not its end.
fn weight_at(weights: &[f64], point: f64) -> Option<usize> {
    let mut end = 0.0;
    weights.iter().position(|weight| {
        end += weight;
        point < end
    })
}

impl FromStr for Temperature {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> anyhow::Result<Self> {
        let temperature: f64 = text.parse()?;
        ensure!(
            temperature.is_finite() && temperature > 0.0,
            "not above 0; --top-k 1 draws nothing"
        );
        Ok(Self(temperature))
    }
}

impl FromStr for TopP {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> anyhow::Result<Self> {
        let share: f64 = text.parse()?;
        ensure!(share > 0.0 && share <= 1.0, "not above 0 and at most 1");
        Ok(Self(share))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{Sampler, Temperature, TopP, nucleus, weight_at};
    use ptxc_core::float::{Bf16, F16};
    use ptxc_core::{HostTensor, Rng, TensorData, TokenId};
    use std::num::NonZeroUsize;

    fn sampler(temperature: f64, top_k: usize, top_p: f64) -> Sampler {
        Sampler {
            temperature: Temperature(temperature),
            top_k: NonZeroUsize::new(top_k).unwrap(),
            top_p: TopP(top_p),
            rng: Rng::new(1),
        }
    }

    /// How often each of 4 tokens is drawn of `logits` in 10,000 draws.
    fn drawn(mut sampler: Sampler, logits: [f32; 4]) -> [u32; 4] {
        let mut counts = [0; 4];
        for _ in 0..10_000 {
            let token = sampler.draw(&logits).unwrap();
            counts[usize::try_from(token.get()).unwrap()] += 1;
        }
        counts
    }

    /// Logits by which tokens 1, 3, 0 and 2 have 4, 3, 2 and 1 tenths of the
    /// probability.
    fn tenths() -> [f32; 4] {
        [2.0_f32, 4.0, 1.0, 3.0].map(f32::ln)
    }

    /// Whether each of `counts` is within 2% of all draws of `expected`.
    fn are_near(counts: [u32; 4], expected: [u32; 4]) -> bool {
        counts.iter().zip(expected).all(|(count, expected)| count.abs_diff(expected) < 200)
    }

    #[test]
    fn tokens_are_drawn_as_often_as_they_are_likely() {
        let counts = drawn(sampler(1.0, 4, 1.0), tenths());

        assert!(are_near(counts, [2000, 4000, 1000, 3000]), "{counts:?}");
    }

    #[test]
    fn a_low_temperature_favours_the_likely_and_a_high_one_evens_them() {
        // At a half, probabilities go as their squares; at two, as roots.
        let low = drawn(sampler(0.5, 4, 1.0), tenths());
        let high = drawn(sampler(2.0, 4, 1.0), tenths());

        assert!(are_near(low, [1333, 5333, 333, 3000]), "{low:?}");
        assert!(are_near(high, [2301, 3254, 1627, 2818]), "{high:?}");
    }

    #[test]
    fn logits_whose_powers_are_past_any_float_are_drawn_by_how_far_apart_they_are() {
        let counts = drawn(sampler(1.0, 4, 1.0), tenths().map(|logit| logit + 1000.0));

        assert!(are_near(counts, [2000, 4000, 1000, 3000]), "{counts:?}");
    }

    #[test]
    fn a_weight_holds_its_start_and_not_its_end() {
        let falls_in = |point| weight_at(&[1.0, 0.5], point);

        assert_eq!([0.0, 0.9, 1.0, 1.4].map(falls_in), [Some(0), Some(0), Some(1), Some(1)]);
        assert_eq!(falls_in(1.5), None);
    }

    #[test]
    fn only_the_top_k_are_drawn_in_their_proportions() {
        let counts = drawn(sampler(1.0, 2, 1.0), tenths());

        assert!(are_near(counts, [0, 5714, 0, 4286]), "{counts:?}");
        assert_eq!((counts[0], counts[2]), (0, 0));
    }

    #[test]
    fn only_the_fewest_that_make_up_top_p_are_drawn() {
        let two = drawn(sampler(1.0, 4, 0.65), tenths());
        let three = drawn(sampler(1.0, 4, 0.75), tenths());

        assert!(are_near(two, [0, 5714, 0, 4286]), "{two:?}");
        assert_eq!((two[0], two[2]), (0, 0));
        assert!(are_near(three, [2222, 4444, 0, 3333]), "{three:?}");
        assert_eq!(three[2], 0);
    }

    #[test]
    fn tokens_that_just_make_up_top_p_need_no_other() {
        assert_eq!([0.5, 0.75, 1.0].map(|share| nucleus(&[1.0, 0.5, 0.5], TopP(share))), [1, 2, 3]);
    }

    #[test]
    fn a_top_k_of_one_takes_the_first_of_the_highest_logits_of_any_float_type() {
        let logits = [-3.0_f32, 2.5, 0.0, 2.5, -1.0];
        let typed: [TensorData; 3] = [
            logits.to_vec().into(),
            logits.map(F16::from_f32).to_vec().into(),
            logits.map(Bf16::from_f32).to_vec().into(),
        ];

        for data in typed {
            let token = sampler(0.6, 1, 0.95).next(&HostTensor::vector(data)).unwrap();
            assert_eq!(token, TokenId::new(1));
        }
    }

    #[test]
    fn logits_that_are_not_floats_or_not_there_are_errors() {
        let mut sampler = sampler(1.0, 4, 1.0);

        let integers = sampler.next(&HostTensor::vector(vec![1_i64].into())).unwrap_err();
        let none = sampler.next(&HostTensor::vector(Vec::<f32>::new().into())).unwrap_err();

        assert!(integers.to_string().contains("not floats"), "{integers}");
        assert!(none.to_string().contains("no logits"), "{none}");
    }

    #[test]
    fn the_same_seed_draws_the_same_tokens() {
        let draws = |seed| {
            let mut sampler = Sampler { rng: Rng::new(seed), ..sampler(1.0, 4, 1.0) };
            (0..50).map(|_| sampler.draw(&tenths()).unwrap()).collect::<Vec<_>>()
        };

        assert_eq!(draws(3), draws(3));
        assert_ne!(draws(3), draws(4));
    }

    #[test]
    fn temperatures_and_shares_out_of_range_are_refused() {
        for refused in ["0", "-1", "inf", "NaN", "warm"] {
            assert!(refused.parse::<Temperature>().is_err(), "{refused}");
        }
        for refused in ["0", "-0.5", "1.1", "NaN", "most"] {
            assert!(refused.parse::<TopP>().is_err(), "{refused}");
        }
        assert_eq!("0.6".parse::<Temperature>().unwrap(), Temperature(0.6));
        assert_eq!("1".parse::<TopP>().unwrap(), TopP(1.0));
    }
}
