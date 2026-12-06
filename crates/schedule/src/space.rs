//! `SearchSpace`: the knobs a sketch exposes to the autotuner, each with
//! the values it may take, and a `Point`, one value of each.

use std::fmt;

/// One choice a rule leaves open, and the values it may take.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Knob {
    /// What it sets, such as `thread_rows`.
    pub name: &'static str,
    /// The values it may take, ascending.
    pub values: &'static [u64],
}

/// A rule's knobs, in a fixed order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SearchSpace {
    knobs: Vec<Knob>,
}

/// A value for each knob of a space, in its knobs' order.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Point(Vec<u64>);

impl SearchSpace {
    /// The space of `knobs`.
    pub(crate) const fn new(knobs: Vec<Knob>) -> Self {
        Self { knobs }
    }

    /// The knobs, in order.
    pub fn knobs(&self) -> &[Knob] {
        &self.knobs
    }

    /// Whether `point` gives each knob one of its values.
    pub fn contains(&self, point: &Point) -> bool {
        point.0.len() == self.knobs.len()
            && self.knobs.iter().zip(&point.0).all(|(knob, value)| knob.values.contains(value))
    }
}

impl Point {
    /// The point giving the knobs `values`, in order.
    pub const fn new(values: Vec<u64>) -> Self {
        Self(values)
    }

    /// The values, in the knobs' order.
    pub fn values(&self) -> &[u64] {
        &self.0
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values: Vec<String> = self.0.iter().map(u64::to_string).collect();
        write!(f, "[{}]", values.join(", "))
    }
}
