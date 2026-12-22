//! `WorkloadKey`: a compute definition's identity apart from its name, by
//! which tuning records and measured records find their workload.

use crate::compute::{ChainInput, ComputeChain, ComputeDef};
use crate::text::print_compute;
use ptxc_core::Idx;
use std::fmt;
use std::fmt::Write;
use std::num::ParseIntError;
use std::str::FromStr;

/// FNV-1a's 64-bit offset basis and prime.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A workload: a hash of a compute definition's text without its name, so
/// the same stage in two models, or twice in one, shares a key.
///
/// Two definitions that collide share records; a schedule never changes
/// what a definition computes, so a wrong trace costs only time, and one
/// whose names do not fit is not replayed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct WorkloadKey(u64);

impl WorkloadKey {
    /// The key of `compute`.
    pub fn of(compute: &ComputeDef) -> Self {
        Self(fnv1a(unnamed(compute).as_bytes()))
    }

    /// The key of `chain`: each stage's definition without its name and
    /// where each of its inputs comes from, so the same chain in two
    /// models shares a key and a lone stage's never collides with it.
    pub fn of_chain(chain: &ComputeChain) -> Self {
        let mut text = String::from("chain\n");
        for stage in chain.stages() {
            text.push_str(&unnamed(stage.compute()));
            for &input in stage.inputs() {
                let _infallible = match input {
                    ChainInput::Param(param) => writeln!(text, "reads param {}", param.index()),
                    ChainInput::Stage(read) => writeln!(text, "reads stage {}", read.index()),
                };
            }
        }
        Self(fnv1a(text.as_bytes()))
    }
}

/// `compute`'s text without its name.
fn unnamed(compute: &ComputeDef) -> String {
    let text = print_compute(compute);
    let named = format!("compute {}(", compute.name());
    text.replacen(&named, "compute (", 1)
}

impl fmt::Display for WorkloadKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// FNV-1a over `bytes`: stable across builds and platforms, unlike the
/// standard library's hasher.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME))
}

impl FromStr for WorkloadKey {
    type Err = ParseIntError;

    /// The key `Display` writes: 16 hexadecimal digits.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        u64::from_str_radix(text, 16).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::fnv1a;

    #[test]
    fn fnv1a_hashes_as_its_reference_vectors_do() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }
}
