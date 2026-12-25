//! A small deterministic random number generator, so what it decides is the
//! same from the same seed.

/// `SplitMix64`, as Java's `SplittableRandom` and xoshiro's seeding use: one
/// 64-bit state, each step a fixed increment mixed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// The generator from `seed`.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 random bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A number in `0..bound`, for a `bound` above 0; 0 for 0.
    pub fn below(&mut self, bound: usize) -> usize {
        let bound = u64::try_from(bound).unwrap_or(u64::MAX);
        if bound == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % bound).unwrap_or(0)
    }

    /// A number from 0 up to but not 1, one of 2^32 evenly spaced.
    pub fn unit(&mut self) -> f64 {
        let high = u32::try_from(self.next_u64() >> 32).unwrap_or(u32::MAX);
        f64::from(high) / 2.0_f64.powi(32)
    }

    /// Whether an event of probability `numerator / denominator` happens.
    pub fn chance(&mut self, numerator: usize, denominator: usize) -> bool {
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
    fn units_spread_evenly_over_zero_to_one() {
        let mut rng = Rng::new(3);

        let mut quarters = [0; 4];
        for _ in 0..10_000 {
            let unit = rng.unit();
            let quarter = [0.25, 0.5, 0.75, 1.0].iter().position(|&end| unit < end).unwrap();
            assert!(unit >= 0.0);
            quarters[quarter] += 1;
        }

        assert!(quarters.iter().all(|count| (2300..2700).contains(count)), "{quarters:?}");
    }

    #[test]
    fn an_event_happens_in_proportion_to_its_chance() {
        let mut rng = Rng::new(11);

        let happened = (0..1000).filter(|_| rng.chance(30, 100)).count();

        assert!((250..350).contains(&happened), "{happened}");
        assert!((0..100).all(|_| !rng.chance(0, 2) && rng.chance(2, 2)));
    }
}
