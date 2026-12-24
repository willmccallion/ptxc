//! `I4`, a signed 4-bit integer, and how a run of them is packed.

/// A signed 4-bit integer, -8 to 7. A host tensor holds one a byte, as
/// XLA's literals do; in device memory and files two share one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct I4(i8);

impl I4 {
    /// The smallest value, -8.
    pub const MIN: Self = Self(-8);
    /// The largest value, 7.
    pub const MAX: Self = Self(7);

    /// `value`, if it is in range.
    pub const fn new(value: i8) -> Option<Self> {
        if value >= Self::MIN.0 && value <= Self::MAX.0 { Some(Self(value)) } else { None }
    }

    /// `value`'s low 4 bits, as two's complement wraps.
    pub const fn wrapping(value: i8) -> Self {
        Self::from_low_bits(value.cast_unsigned())
    }

    /// The value.
    pub const fn get(self) -> i8 {
        self.0
    }

    /// `elements` two a byte, the first in the low half, as ONNX packs them;
    /// the high half of an odd run's last byte is 0.
    pub fn pack(elements: &[Self]) -> Vec<u8> {
        let byte = |pair: &[Self]| {
            pair.iter().rev().fold(0, |byte, element| (byte << 4) + element.to_low_bits())
        };
        elements.chunks(2).map(byte).collect()
    }

    /// Both integers of each of `bytes`, as `pack` lays them out: one more
    /// than an odd run held.
    pub fn unpack(bytes: &[u8]) -> Vec<Self> {
        bytes.iter().flat_map(|&byte| [byte, byte >> 4]).map(Self::from_low_bits).collect()
    }

    /// The integer whose two's complement is the low 4 bits of `bits`.
    const fn from_low_bits(bits: u8) -> Self {
        Self((bits << 4).cast_signed() >> 4)
    }

    /// The two's complement, in the low 4 bits.
    const fn to_low_bits(self) -> u8 {
        self.0.cast_unsigned() & 0xF
    }
}
