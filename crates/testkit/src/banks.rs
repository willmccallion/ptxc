//! Shared-memory bank conflicts, counted as Nsight Compute counts them: in
//! the wavefronts one warp's access takes.

use ptxc_core::ByteOffset;
use std::collections::{BTreeMap, BTreeSet};

/// The lanes of a warp.
pub const WARP_LANES: usize = 32;

/// Shared memory's banks, each serving one word a wavefront.
const BANKS: u64 = 32;

/// The bytes of a bank's word.
const WORD_BYTES: u64 = 4;

/// How many bytes each lane reads or writes in one shared-memory access.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AccessWidth {
    /// One word, as `ld.shared.f32`.
    Four,
    /// Two words, as `ld.shared.v2.f32`.
    Eight,
    /// Four words, as `ld.shared.v4.f32` or a 16-byte `cp.async`.
    Sixteen,
}

impl AccessWidth {
    const fn bytes(self) -> u64 {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
            Self::Sixteen => 16,
        }
    }

    /// The lanes shared memory serves together: as many as touch 128 bytes,
    /// one word in each bank.
    const fn lanes_per_phase(self) -> usize {
        match self {
            Self::Four => 32,
            Self::Eight => 16,
            Self::Sixteen => 8,
        }
    }

    /// The wavefronts a warp's access of this width takes without
    /// conflicts: one a phase.
    pub const fn fewest_wavefronts(self) -> Wavefronts {
        Wavefronts(WARP_LANES / self.lanes_per_phase())
    }
}

/// A number of shared-memory wavefronts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Wavefronts(usize);

impl Wavefronts {
    /// The count.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// The wavefronts shared memory takes to serve one warp's access, lane `l`
/// touching `width` bytes from `addresses[l]`.
///
/// The lanes split into phases of 128 bytes: the whole warp for 4-byte
/// accesses, halves for 8-byte and quarters for 16-byte. A phase takes as
/// many wavefronts as the most distinct words any one bank must deliver,
/// lanes touching the same word sharing it, so a conflict-free access takes
/// one wavefront a phase.
pub fn wavefronts(addresses: &[ByteOffset; WARP_LANES], width: AccessWidth) -> Wavefronts {
    let phases = addresses.chunks(width.lanes_per_phase());
    Wavefronts(phases.map(|phase| phase_wavefronts(phase, width)).sum())
}

/// The wavefronts one phase of an access takes.
fn phase_wavefronts(addresses: &[ByteOffset], width: AccessWidth) -> usize {
    let mut words_by_bank: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    for address in addresses {
        let first = address.get() / WORD_BYTES;
        for word in first..first + width.bytes() / WORD_BYTES {
            let _ = words_by_bank.entry(word % BANKS).or_default().insert(word);
        }
    }
    words_by_bank.values().map(BTreeSet::len).max().unwrap_or(0)
}
