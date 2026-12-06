//! Search on a known objective: evolutionary search, ranking points by a
//! model of the objective, finds the best point in fewer measurements than
//! random search.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use ptxc_autotune::{Evolution, EvolutionarySearch, Measured, RandomSearch, SearchStrategy};
use ptxc_core::{DType, Dim, Microseconds, Shape};
use ptxc_loop::{BinaryOp, ComputeBuilder, ComputeName, ReduceOp, TensorExpr, TensorName, VarName};
use ptxc_schedule::{Point, SearchSpace, default_sketch};
use ptxc_target::{SmVersion, preset};
use std::sync::Arc;

/// The measurements a search may spend.
const BUDGET: usize = 400;

/// The points a round proposes.
const ROUND: usize = 8;

/// The CUDA-core sketch's space of a small f32 product: six knobs.
fn space() -> SearchSpace {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let shape = |dims: &[u64]| Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[64, 64]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[64, 64]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(64));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(64));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(64));
    let body = TensorExpr::Binary(
        BinaryOp::Mul,
        Box::new(TensorExpr::load(lhs, vec![i, k])),
        Box::new(TensorExpr::load(rhs, vec![k, j])),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    let compute = Arc::new(compute.finish().unwrap());
    default_sketch(&compute, &preset(SmVersion::SM_89).unwrap()).space()
}

/// The objective: each knob's distance, in its domain, from the best
/// point's value, squared and summed, plus one.
fn objective(space: &SearchSpace, best: &Point, point: &Point) -> f64 {
    let position = |values: &[u64], value: u64| values.iter().position(|&v| v == value).unwrap();
    let distance: usize = space
        .knobs()
        .iter()
        .zip(best.values().iter().zip(point.values()))
        .map(|(knob, (&target, &value))| {
            position(knob.values, target).abs_diff(position(knob.values, value)).pow(2)
        })
        .sum();
    1.0 + f64::from(u32::try_from(distance).unwrap())
}

/// The measurements `strategy` spends before it measures `best`, or the
/// budget if it never does.
fn measurements_to_find(
    space: &SearchSpace,
    best: &Point,
    strategy: &mut dyn SearchStrategy,
) -> usize {
    let mut history: Vec<Measured> = Vec::new();
    while history.len() < BUDGET {
        let proposed = strategy.propose(space, &history, ROUND);
        assert!(!proposed.is_empty(), "the space ran out");
        for point in proposed {
            let latency = Microseconds::new(objective(space, best, &point));
            let found = &point == best;
            history.push(Measured { point, latency: Some(latency) });
            if found {
                return history.len();
            }
        }
    }
    BUDGET
}

#[test]
fn evolutionary_search_finds_the_best_point_in_fewer_measurements_than_random() {
    let space = space();
    let best = Point::new(vec![8, 16, 4, 2, 32, 3]);
    let seeds = 0..8_u64;

    let evolved: usize = seeds
        .clone()
        .map(|seed| {
            let model = |point: &Point| Some(objective(&space, &best, point));
            let mut search = EvolutionarySearch::new(seed, Evolution::DEFAULT, model);
            measurements_to_find(&space, &best, &mut search)
        })
        .sum();
    let random: usize =
        seeds.map(|seed| measurements_to_find(&space, &best, &mut RandomSearch::new(seed))).sum();

    assert!(evolved * 4 < random, "evolutionary {evolved}, random {random}");
}

#[test]
fn a_search_never_proposes_a_point_already_measured() {
    let space = space();
    let best = Point::new(vec![8, 16, 4, 2, 32, 3]);
    let model = |point: &Point| Some(objective(&space, &best, point));
    let mut strategies: [Box<dyn SearchStrategy>; 2] = [
        Box::new(EvolutionarySearch::new(3, Evolution::DEFAULT, model)),
        Box::new(RandomSearch::new(3)),
    ];

    for strategy in &mut strategies {
        let mut history: Vec<Measured> = Vec::new();
        for _ in 0..10 {
            for point in strategy.propose(&space, &history, ROUND) {
                assert!(history.iter().all(|measured| measured.point != point), "{point}");
                assert!(space.contains(&point), "{point}");
                history.push(Measured { point, latency: None });
            }
        }
        assert_eq!(history.len(), 10 * ROUND);
    }
}

#[test]
fn without_exploring_a_search_proposes_its_best_scored_points_best_first() {
    let space = space();
    let best = Point::new(vec![8, 16, 4, 2, 32, 3]);
    let model = |point: &Point| Some(objective(&space, &best, point));
    let evolution = Evolution { explore_percent: 0, ..Evolution::DEFAULT };
    let mut search = EvolutionarySearch::new(5, evolution, model);

    let proposed = search.propose(&space, &[], ROUND);

    let scores: Vec<f64> = proposed.iter().map(|point| objective(&space, &best, point)).collect();
    assert_eq!(proposed.len(), ROUND);
    assert!(scores.is_sorted(), "{scores:?}");
}

#[test]
fn a_search_from_one_seed_proposes_the_same_points_when_its_model_ties_them() {
    // A model that scores every point alike leaves the order to the search.
    let space = space();
    let proposals = || {
        let mut search = EvolutionarySearch::new(9, Evolution::DEFAULT, |_: &Point| Some(1.0));
        search.propose(&space, &[], ROUND)
    };

    let (first, second) = (proposals(), proposals());

    assert_eq!(first, second);
}
