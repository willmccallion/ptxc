//! Tensor elements as little-endian bytes, as device memory and program
//! files hold them: floats by their bits, booleans as one byte, 0 or 1, and
//! 4-bit integers two to a byte.

use crate::dtype::DType;
use crate::float::{Bf16, F8E4M3Fn, F8E5M2, F16};
use crate::int4::I4;
use crate::size::ElementCount;
use crate::tensor::TensorData;
use thiserror::Error;

/// Bytes that are not a tensor of the expected type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BytesError {
    /// The length is not what the elements take.
    #[error("{length} bytes do not hold {} {dtype:?} elements", .count.get())]
    Length {
        /// The element type.
        dtype: DType,
        /// The number of elements.
        count: ElementCount,
        /// The number of bytes.
        length: usize,
    },
    /// A boolean byte other than 0 or 1.
    #[error("boolean element {index} is the byte {byte}, not 0 or 1")]
    Bool {
        /// The element's position.
        index: usize,
        /// The byte.
        byte: u8,
    },
}

impl TensorData {
    /// The elements as little-endian bytes.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_le_bytes(&mut bytes);
        bytes
    }

    /// Adds the elements to `bytes` as little-endian bytes.
    pub fn append_le_bytes(&self, bytes: &mut Vec<u8>) {
        match self {
            Self::F32(v) => encode(v, bytes, f32::to_le_bytes),
            Self::F16(v) => encode(v, bytes, |x| x.to_bits().to_le_bytes()),
            Self::Bf16(v) => encode(v, bytes, |x| x.to_bits().to_le_bytes()),
            Self::F8E4M3Fn(v) => encode(v, bytes, |x| [x.to_bits()]),
            Self::F8E5M2(v) => encode(v, bytes, |x| [x.to_bits()]),
            Self::I4(v) => bytes.extend(I4::pack(v)),
            Self::I8(v) => encode(v, bytes, i8::to_le_bytes),
            Self::U8(v) => bytes.extend_from_slice(v),
            Self::I32(v) => encode(v, bytes, i32::to_le_bytes),
            Self::I64(v) => encode(v, bytes, i64::to_le_bytes),
            Self::Bool(v) => encode(v, bytes, |x| [u8::from(x)]),
        }
    }

    /// Whether `other` has the same type and the same bits: a NaN is the same
    /// as itself, and zeros of different signs are not the same.
    pub fn same_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => alike(a, b, f32::to_bits),
            (Self::F16(a), Self::F16(b)) => alike(a, b, F16::to_bits),
            (Self::Bf16(a), Self::Bf16(b)) => alike(a, b, Bf16::to_bits),
            (Self::F8E4M3Fn(a), Self::F8E4M3Fn(b)) => alike(a, b, F8E4M3Fn::to_bits),
            (Self::F8E5M2(a), Self::F8E5M2(b)) => alike(a, b, F8E5M2::to_bits),
            (Self::I4(a), Self::I4(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }

    /// `count` elements of `dtype` from their little-endian bytes.
    pub fn from_le_bytes(
        dtype: DType,
        count: ElementCount,
        bytes: &[u8],
    ) -> Result<Self, BytesError> {
        let length = bytes.len();
        let mismatch = BytesError::Length { dtype, count, length };
        let expected = count.in_bytes(dtype).map_err(|_| mismatch)?.get();
        if u64::try_from(length) != Ok(expected) {
            return Err(mismatch);
        }
        Ok(match dtype {
            DType::F32 => decode(bytes, f32::from_le_bytes).into(),
            DType::F16 => decode(bytes, |b| F16::from_bits(u16::from_le_bytes(b))).into(),
            DType::Bf16 => decode(bytes, |b| Bf16::from_bits(u16::from_le_bytes(b))).into(),
            DType::F8E4M3Fn => decode(bytes, |[b]| F8E4M3Fn::from_bits(b)).into(),
            DType::F8E5M2 => decode(bytes, |[b]| F8E5M2::from_bits(b)).into(),
            DType::I4 => {
                let mut elements = I4::unpack(bytes);
                elements.truncate(usize::try_from(count.get()).map_err(|_| mismatch)?);
                elements.into()
            }
            DType::I8 => decode(bytes, i8::from_le_bytes).into(),
            DType::U8 => bytes.to_vec().into(),
            DType::I32 => decode(bytes, i32::from_le_bytes).into(),
            DType::I64 => decode(bytes, i64::from_le_bytes).into(),
            DType::Bool => decode_bools(bytes)?.into(),
        })
    }
}

/// Whether `a` and `b` are as long and each pair has the same `bits`.
fn alike<T: Copy, B: PartialEq>(a: &[T], b: &[T], bits: impl Fn(T) -> B) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| bits(a) == bits(b))
}

/// Adds each of `elements` to `bytes`, in the `N` bytes `encoded` gives.
fn encode<const N: usize, T: Copy>(
    elements: &[T],
    bytes: &mut Vec<u8>,
    encoded: impl Fn(T) -> [u8; N],
) {
    let start = bytes.len();
    bytes.resize(start + elements.len() * N, 0);
    for (to, &element) in bytes[start..].as_chunks_mut::<N>().0.iter_mut().zip(elements) {
        *to = encoded(element);
    }
}

/// Each `N`-byte element of `bytes`, whole elements, decoded by `element`.
fn decode<const N: usize, T>(bytes: &[u8], element: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|&chunk| element(chunk)).collect()
}

fn decode_bools(bytes: &[u8]) -> Result<Vec<bool>, BytesError> {
    bytes
        .iter()
        .enumerate()
        .map(|(index, &byte)| match byte {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BytesError::Bool { index, byte }),
        })
        .collect()
}
