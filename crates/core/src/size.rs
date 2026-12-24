//! Size and offset newtypes: `ElementCount`, `BitSize`, `ByteSize`,
//! `ByteOffset` and `Alignment`.

use crate::dtype::DType;
use thiserror::Error;

/// A size or offset computation that does not fit, or an invalid alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SizeError {
    /// `count` elements of `dtype` take more than `u64::MAX` bytes.
    #[error("{} elements of {dtype:?} take more than 2^64 bytes", .count.get())]
    ByteSizeOverflow {
        /// The element count.
        count: ElementCount,
        /// The element type.
        dtype: DType,
    },
    /// Rounding `offset` up to `alignment` passes `u64::MAX`.
    #[error("aligning offset {} to {} bytes passes 2^64", .offset.get(), .alignment.get())]
    OffsetOverflow {
        /// The offset being aligned.
        offset: ByteOffset,
        /// The alignment.
        alignment: Alignment,
    },
    /// An alignment that is not a power of two.
    #[error("alignment {0} is not a power of two")]
    NotPowerOfTwo(u64),
}

/// A number of tensor elements.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ElementCount(u64);

impl ElementCount {
    /// Wraps a count.
    pub const fn new(count: u64) -> Self {
        Self(count)
    }

    /// The count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The count as the nearest `f32`, for averages; exact below 2^24.
    #[expect(clippy::cast_precision_loss, reason = "rounds to nearest, as an average needs")]
    pub const fn to_f32(self) -> f32 {
        self.0 as f32
    }

    /// The bytes `self` elements of `dtype` occupy, side by side.
    pub const fn in_bytes(self, dtype: DType) -> Result<ByteSize, SizeError> {
        // Eight elements of `b` bits fill `b` bytes, so no size that fits in
        // bytes overflows on the way.
        let bits = dtype.bits().0;
        let rest = BitSize(self.0 % BITS_PER_BYTE * bits).in_bytes().0;
        if let Some(whole) = (self.0 / BITS_PER_BYTE).checked_mul(bits)
            && let Some(bytes) = whole.checked_add(rest)
        {
            return Ok(ByteSize(bytes));
        }
        Err(SizeError::ByteSizeOverflow { count: self, dtype })
    }
}

const BITS_PER_BYTE: u64 = 8;

/// A size in bits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BitSize(u64);

impl BitSize {
    /// Wraps a size.
    pub const fn new(bits: u64) -> Self {
        Self(bits)
    }

    /// The size.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The whole bytes that hold it.
    pub const fn in_bytes(self) -> ByteSize {
        ByteSize(self.0.div_ceil(BITS_PER_BYTE))
    }
}

/// A size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ByteSize(u64);

impl ByteSize {
    /// Wraps a size.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The size.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// An offset in bytes from the start of a buffer.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ByteOffset(u64);

impl ByteOffset {
    /// Wraps an offset.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The offset.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether `self` is a multiple of `alignment`.
    pub const fn is_aligned(self, alignment: Alignment) -> bool {
        self.0 & (alignment.0 - 1) == 0
    }

    /// The smallest offset at or after `self` that is a multiple of
    /// `alignment`.
    pub const fn align_up(self, alignment: Alignment) -> Result<Self, SizeError> {
        let mask = alignment.0 - 1;
        match self.0.checked_add(mask) {
            Some(bumped) => Ok(Self(bumped & !mask)),
            None => Err(SizeError::OffsetOverflow { offset: self, alignment }),
        }
    }
}

/// A byte alignment, always a power of two.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Alignment(u64);

impl Alignment {
    /// The alignment `cudaMalloc` guarantees, 256 bytes.
    pub const CUDA_MALLOC: Self = Self(256);

    /// Parses an alignment in bytes.
    pub const fn new(bytes: u64) -> Result<Self, SizeError> {
        if bytes.is_power_of_two() { Ok(Self(bytes)) } else { Err(SizeError::NotPowerOfTwo(bytes)) }
    }

    /// The alignment in bytes.
    pub const fn get(self) -> u64 {
        self.0
    }
}
