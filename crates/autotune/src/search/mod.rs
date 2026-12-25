//! Search over a sketch's knobs.

mod evolutionary;
mod random;
mod strategy;

pub use evolutionary::{Evolution, EvolutionarySearch};
pub use random::RandomSearch;
pub use strategy::{Measured, SearchStrategy};
