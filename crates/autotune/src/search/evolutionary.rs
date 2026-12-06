//! Evolutionary search guided by the cost model, as Ansor's: a population
//! seeded from the best points measured and random ones, bred over a few
//! generations by mutating one knob and crossing two points, each child
//! ranked by the model; the best unmeasured are proposed, with some random
//! points kept to explore what the model misjudges.

use super::rng::Rng;
use super::strategy::{Measured, SearchStrategy, fresh_random, measured_points, random_point};
use ptxc_core::Microseconds;
use ptxc_schedule::{Point, SearchSpace};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// How a search breeds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Evolution {
    /// The points each generation keeps.
    pub population: usize,
    /// The generations bred before proposing.
    pub generations: usize,
    /// The percentage of children crossed from two parents rather than
    /// mutated from one.
    pub crossover_percent: usize,
    /// The percentage of each proposal drawn at random, to explore.
    pub explore_percent: usize,
}

impl Evolution {
    /// Ansor's shape at a smaller population, as ptxc's spaces are smaller.
    pub const DEFAULT: Self =
        Self { population: 64, generations: 4, crossover_percent: 30, explore_percent: 20 };
}

/// Evolutionary search from a seed, ranking points by `score`: a point's
/// predicted latency, or none where it gives no schedule.
pub struct EvolutionarySearch<S> {
    rng: Rng,
    evolution: Evolution,
    score: S,
    scores: HashMap<Point, Option<f64>>,
    /// The points scored, in the order first scored: drawn from the seed,
    /// so equally scored points rank alike from run to run, as the map's
    /// order would not.
    scored_order: Vec<Point>,
}

impl<S: FnMut(&Point) -> Option<f64>> EvolutionarySearch<S> {
    /// The search from `seed`, breeding as `evolution` says, ranking by
    /// `score`.
    pub fn new(seed: u64, evolution: Evolution, score: S) -> Self {
        Self {
            rng: Rng::new(seed),
            evolution,
            score,
            scores: HashMap::new(),
            scored_order: Vec::new(),
        }
    }

    /// `point`'s score, computed once.
    fn scored(&mut self, point: &Point) -> Option<f64> {
        if let Some(&known) = self.scores.get(point) {
            return known;
        }
        let score = (self.score)(point);
        let _new = self.scores.insert(point.clone(), score);
        self.scored_order.push(point.clone());
        score
    }

    /// The first population: the best measured points, up to half of it,
    /// and random points for the rest.
    fn seeded(&mut self, space: &SearchSpace, history: &[Measured]) -> Vec<Point> {
        let mut timed: Vec<&Measured> =
            history.iter().filter(|measured| measured.latency.is_some()).collect();
        timed.sort_by(|a, b| latency_order(a, b));
        let mut population: Vec<Point> = timed
            .into_iter()
            .take(self.evolution.population / 2)
            .map(|measured| measured.point.clone())
            .collect();
        while population.len() < self.evolution.population {
            population.push(random_point(space, &mut self.rng));
        }
        population
    }

    /// One generation: `population` and its children, the best scored kept.
    fn generation(&mut self, space: &SearchSpace, population: &[Point]) -> Vec<Point> {
        let mut pool: Vec<Point> = population.to_vec();
        for _ in 0..self.evolution.population {
            let crossed = self.rng.chance(self.evolution.crossover_percent, 100);
            let child = if crossed {
                let (first, second) = (self.chosen(population), self.chosen(population));
                self.crossover(&first, &second)
            } else {
                let parent = self.chosen(population);
                self.mutate(space, &parent)
            };
            pool.push(child);
        }
        self.best(pool, self.evolution.population, &HashSet::new())
    }

    /// The better scored of two random members of `population`.
    fn chosen(&mut self, population: &[Point]) -> Point {
        let first = population[self.rng.below(population.len())].clone();
        let second = population[self.rng.below(population.len())].clone();
        let better = |score: Option<f64>| score.unwrap_or(f64::INFINITY);
        if better(self.scored(&second)) < better(self.scored(&first)) { second } else { first }
    }

    /// `parent` with one knob set to another of its values, where it has one.
    fn mutate(&mut self, space: &SearchSpace, parent: &Point) -> Point {
        let mut values = parent.values().to_vec();
        let at = self.rng.below(values.len());
        let domain = space.knobs()[at].values;
        values[at] = domain[self.rng.below(domain.len())];
        Point::new(values)
    }

    /// Each knob's value from `first` or `second`, at random.
    fn crossover(&mut self, first: &Point, second: &Point) -> Point {
        let pairs = first.values().iter().zip(second.values());
        let values = pairs.map(|(&a, &b)| if self.rng.chance(1, 2) { a } else { b });
        Point::new(values.collect())
    }

    /// Up to `count` of `pool`'s distinct points outside `excluded` that
    /// give a schedule, best scored first.
    fn best(&mut self, pool: Vec<Point>, count: usize, excluded: &HashSet<Point>) -> Vec<Point> {
        let mut seen = HashSet::new();
        let mut scored: Vec<(f64, Point)> = Vec::new();
        for point in pool {
            if excluded.contains(&point) || !seen.insert(point.clone()) {
                continue;
            }
            if let Some(score) = self.scored(&point) {
                scored.push((score, point));
            }
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        scored.into_iter().take(count).map(|(_, point)| point).collect()
    }
}

impl<S: FnMut(&Point) -> Option<f64>> SearchStrategy for EvolutionarySearch<S> {
    fn propose(&mut self, space: &SearchSpace, history: &[Measured], count: usize) -> Vec<Point> {
        let mut population = self.seeded(space, history);
        for _ in 0..self.evolution.generations {
            population = self.generation(space, &population);
        }
        let mut taken = measured_points(history);
        let exploring = count * self.evolution.explore_percent / 100;
        let bred = self.scored_order.clone();
        let mut proposed = self.best(bred, count - exploring, &taken);
        taken.extend(proposed.iter().cloned());
        let wanted = count - proposed.len();
        let attempts = wanted.saturating_mul(64);
        proposed.extend(fresh_random(space, &mut self.rng, &mut taken, (wanted, attempts)));
        proposed
    }
}

impl<S> fmt::Debug for EvolutionarySearch<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EvolutionarySearch({:?}, {} scored)", self.evolution, self.scores.len())
    }
}

/// `a` and `b` by latency, those without one last.
fn latency_order(a: &Measured, b: &Measured) -> std::cmp::Ordering {
    let latency = |measured: &Measured| measured.latency.map_or(f64::INFINITY, Microseconds::get);
    latency(a).total_cmp(&latency(b))
}

#[cfg(test)]
mod tests {
    use super::{Evolution, EvolutionarySearch};
    use crate::search::Measured;
    use ptxc_core::{DType, Dim, Microseconds, Shape};
    use ptxc_loop::{ComputeBuilder, ComputeName, ReduceOp, TensorExpr, TensorName, VarName};
    use ptxc_schedule::{Point, SearchSpace, default_sketch};
    use ptxc_target::{SmVersion, preset};
    use std::sync::Arc;

    /// The CUDA-core sketch's space of a 64-cube f32 product.
    fn space() -> SearchSpace {
        let mut compute = ComputeBuilder::new(ComputeName::new("product"));
        let shape = Shape::new(vec![Dim::new(64), Dim::new(64)]).unwrap();
        let lhs = compute.input(TensorName::new("a"), DType::F32, shape.clone());
        let rhs = compute.input(TensorName::new("b"), DType::F32, shape);
        let (_, i) = compute.spatial(VarName::new("i"), Dim::new(64));
        let (_, j) = compute.spatial(VarName::new("j"), Dim::new(64));
        let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(64));
        let body = Box::new(TensorExpr::Binary(
            ptxc_loop::BinaryOp::Mul,
            Box::new(TensorExpr::load(lhs, vec![i, k])),
            Box::new(TensorExpr::load(rhs, vec![k, j])),
        ));
        compute.output(
            TensorName::new("out"),
            TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body },
        );
        let compute = Arc::new(compute.finish().unwrap());
        default_sketch(&compute, &preset(SmVersion::SM_89).unwrap()).space()
    }

    /// A point whose score is its first value.
    fn point(first: u64) -> Point {
        Point::new(vec![first])
    }

    fn by_first_value(point: &Point) -> Option<f64> {
        point.values().first().map(|&first| f64::from(u32::try_from(first).unwrap()))
    }

    #[test]
    fn the_first_population_is_the_fastest_measured_half_then_random_points() {
        let evolution = Evolution { population: 2, ..Evolution::DEFAULT };
        let mut search = EvolutionarySearch::new(1, evolution, by_first_value);
        let timed = |first, latency: Option<f64>| Measured {
            point: point(first),
            latency: latency.map(Microseconds::new),
        };
        let history =
            [timed(1, Some(3.0)), timed(2, Some(1.0)), timed(3, None), timed(4, Some(2.0))];

        let seeded = search.seeded(&space(), &history);

        assert_eq!(seeded.len(), 2);
        assert_eq!(seeded[0], point(2));
        assert_eq!(seeded[1].values().len(), space().knobs().len());
    }

    #[test]
    fn a_tournament_of_two_keeps_the_better_scored() {
        // The better of two random draws is the better point unless both
        // draws are the worse: three times in four.
        let mut search = EvolutionarySearch::new(2, Evolution::DEFAULT, by_first_value);
        let population = [point(1), point(9)];

        let better = (0..400).filter(|_| search.chosen(&population) == point(1)).count();

        assert!((270..330).contains(&better), "{better}");
    }
}
