//! A small deterministic random number generator, so a search is the same
//! from the same seed.

/// `SplitMix64`, as Java's `SplittableRandom` and xoshiro's seeding use: one
/// 64-bit state, each step a fixed increment mixed.
#[derive(Clone, Debug)]
pub(crate) struct Rng(u64);

impl Rng {
    /// The generator from `seed`.
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 random bits.
    pub(crate) const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A number in `0..bound`, for a `bound` above 0; 0 for 0.
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        let bound = u64::try_from(bound).unwrap_or(u64::MAX);
        if bound == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % bound).unwrap_or(0)
    }

    /// Whether an event of probability `numerator / denominator` happens.
    pub(crate) fn chance(&mut self, numerator: usize, denominator: usize) -> bool {
        self.below(denominator) < numerator
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    #[test]
    fn splitmix64_gives_its_reference_sequence() {
        // The first outputs from seed 0, as the reference implementation
        // prints them.
        let mut rng = Rng::new(0);

        let first: Vec<u64> = (0..3).map(|_| rng.next_u64()).collect();

        assert_eq!(first, [0xe220_a839_7b1d_cdaf, 0x6e78_9e6a_a1b9_65f4, 0x06c4_5d18_8009_454f]);
    }

    #[test]
    fn a_draw_below_a_bound_stays_below_it() {
        let mut rng = Rng::new(7);

        assert!((0..1000).all(|_| rng.below(5) < 5));
        assert_eq!(rng.below(0), 0);
    }

    #[test]
    fn an_event_happens_in_proportion_to_its_chance() {
        let mut rng = Rng::new(11);

        let happened = (0..1000).filter(|_| rng.chance(30, 100)).count();

        assert!((250..350).contains(&happened), "{happened}");
        assert!((0..100).all(|_| !rng.chance(0, 2) && rng.chance(2, 2)));
    }
}
