//! Quantization parameters: `Scale`, `ZeroPoint` and per-tensor, per-axis or
//! per-block `QuantParams`, as ONNX's `QuantizeLinear` and `DequantizeLinear` take them.

use crate::dtype::DType;
use crate::float::{Bf16, F16};
use crate::int4::I4;
use crate::layout::transposed_elements;
use crate::shape::{Axis, Dim, Shape};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::ops::RangeInclusive;
use std::sync::Arc;
use thiserror::Error;

/// Quantization parameters that ptxc does not accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum QuantError {
    /// A zero point outside the quantized type's range.
    #[error("zero point {} is out of range for {dtype:?}", .zero_point.get())]
    ZeroPointOutOfRange {
        /// The zero point.
        zero_point: ZeroPoint,
        /// The quantized type.
        dtype: QuantDType,
    },
}

/// The step between adjacent quantized values. Equality and hashing compare
/// bits, so a `Scale` can sit in an `Eq + Hash` op attribute.
#[derive(Clone, Copy, Debug)]
pub struct Scale(f32);

impl Scale {
    /// Wraps a scale.
    pub const fn new(scale: f32) -> Self {
        Self(scale)
    }

    /// The scale.
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Whether the float type `dtype` holds the scale exactly.
    pub fn is_exact_in(self, dtype: DType) -> bool {
        let held = match dtype {
            DType::F16 => F16::from_f32(self.0).to_f32(),
            DType::Bf16 => Bf16::from_f32(self.0).to_f32(),
            _ => return dtype == DType::F32,
        };
        held.to_bits() == self.0.to_bits()
    }
}

impl PartialEq for Scale {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Scale {}

impl Hash for Scale {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// The quantized value that represents real zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ZeroPoint(i32);

impl ZeroPoint {
    /// Wraps a zero point.
    pub const fn new(zero_point: i32) -> Self {
        Self(zero_point)
    }

    /// The zero point.
    pub const fn get(self) -> i32 {
        self.0
    }
}

/// The element type of a quantized tensor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum QuantDType {
    /// Signed 4-bit integers.
    I4,
    /// Signed 8-bit integers.
    I8,
    /// Unsigned 8-bit integers.
    U8,
    /// Signed 32-bit integers, as QDQ models store matmul and conv biases.
    I32,
    /// FP8 E4M3FN.
    F8E4M3Fn,
    /// FP8 E5M2.
    F8E5M2,
}

impl QuantDType {
    /// The tensor element type.
    pub const fn dtype(self) -> DType {
        match self {
            Self::I4 => DType::I4,
            Self::I8 => DType::I8,
            Self::U8 => DType::U8,
            Self::I32 => DType::I32,
            Self::F8E4M3Fn => DType::F8E4M3Fn,
            Self::F8E5M2 => DType::F8E5M2,
        }
    }

    /// The zero points ptxc accepts for this type.
    fn zero_point_range(self) -> RangeInclusive<i32> {
        match self {
            Self::I4 => i32::from(I4::MIN.get())..=i32::from(I4::MAX.get()),
            Self::I8 => i32::from(i8::MIN)..=i32::from(i8::MAX),
            Self::U8 => i32::from(u8::MIN)..=i32::from(u8::MAX),
            Self::I32 => i32::MIN..=i32::MAX,
            // NOTE: ONNX allows any FP8 value as an FP8 zero point. ptxc
            // accepts only 0, which is what ORT's quantizer and TensorRT
            // produce, so the zero point stays an integer for every type.
            Self::F8E4M3Fn | Self::F8E5M2 => 0..=0,
        }
    }
}

/// One affine map between real and quantized values:
/// `real = scale * (quantized - zero_point)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Affine {
    /// The step between adjacent quantized values.
    pub scale: Scale,
    /// The quantized value that represents real zero.
    pub zero_point: ZeroPoint,
}

/// How many neighbours along an axis share an affine map, as ONNX's
/// `block_size`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlockSize(NonZeroU64);

impl BlockSize {
    /// A block of `elements`, or `None` if there are none.
    pub const fn new(elements: u64) -> Option<Self> {
        match NonZeroU64::new(elements) {
            Some(elements) => Some(Self(elements)),
            None => None,
        }
    }

    /// The elements in a block.
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// The blocks an axis of extent `dim` divides into, the last holding
    /// what is left.
    #[must_use]
    pub const fn blocks_in(self, dim: Dim) -> Dim {
        Dim::new(dim.get().div_ceil(self.get()))
    }
}

/// Which elements share an affine map.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Granularity {
    /// One map for the whole tensor.
    PerTensor(Affine),
    /// One map per index along `axis`, in index order.
    PerAxis {
        /// The axis the maps vary along.
        axis: Axis,
        /// One map per index along `axis`.
        maps: Vec<Affine>,
    },
    /// One map per block along an axis, and per index along every other, as
    /// ONNX's blocked quantization. Passes clone a node's attributes, and a
    /// matrix of 4-bit weights has a map for every few dozen elements, so
    /// clones share them.
    PerBlock(Arc<BlockMaps>),
}

/// The maps of a tensor quantized in blocks.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BlockMaps {
    /// The axis divided into blocks.
    pub axis: Axis,
    /// The elements in a block.
    pub block: BlockSize,
    /// One map per block, in row-major order over
    /// [`Granularity::maps_shape`].
    pub maps: Vec<Affine>,
}

impl Granularity {
    /// The maps, in the order of the elements they are for.
    pub fn maps(&self) -> &[Affine] {
        match self {
            Self::PerTensor(map) => std::slice::from_ref(map),
            Self::PerAxis { maps, .. } => maps,
            Self::PerBlock(blocks) => &blocks.maps,
        }
    }

    /// The shape the maps of a tensor of `shape` fill, as ONNX shapes a
    /// scale: a scalar, a vector along the axis, or `shape` with the axis
    /// counted in blocks. `None` if the tensor has no such axis.
    pub fn maps_shape(&self, shape: &Shape) -> Option<Shape> {
        match self {
            Self::PerTensor(_) => Some(Shape::scalar()),
            Self::PerAxis { axis, .. } => shape.dim(*axis).map(Shape::vector),
            Self::PerBlock(blocks) => {
                let mut dims = shape.dims().to_vec();
                let blocked = dims.get_mut(blocks.axis.index())?;
                *blocked = blocks.block.blocks_in(*blocked);
                Shape::new(dims).ok()
            }
        }
    }

    /// The maps of the transpose by `permutation` of a tensor of `shape`,
    /// each moved with the elements it is for; `None` if the tensor has no
    /// such axis, or another number of blocks than there are maps.
    pub fn transposed(&self, shape: &Shape, permutation: &[Axis]) -> Option<Self> {
        let moved =
            |axis: Axis| permutation.iter().position(|&source| source == axis).map(Axis::new);
        Some(match self {
            Self::PerTensor(map) => Self::PerTensor(*map),
            Self::PerAxis { axis, maps } => {
                Self::PerAxis { axis: moved(*axis)?, maps: maps.clone() }
            }
            Self::PerBlock(blocks) => {
                let maps = transposed_elements(&blocks.maps, &self.maps_shape(shape)?, permutation);
                let axis = moved(blocks.axis)?;
                Self::PerBlock(Arc::new(BlockMaps { axis, block: blocks.block, maps: maps? }))
            }
        })
    }
}

/// How a tensor is quantized: its quantized type and its affine maps.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct QuantParams {
    dtype: QuantDType,
    granularity: Granularity,
}

impl QuantParams {
    /// Parameters for `dtype`, checking every zero point against its range.
    pub fn new(dtype: QuantDType, granularity: Granularity) -> Result<Self, QuantError> {
        let range = dtype.zero_point_range();
        if let Some(map) = granularity.maps().iter().find(|map| !range.contains(&map.zero_point.0))
        {
            return Err(QuantError::ZeroPointOutOfRange { zero_point: map.zero_point, dtype });
        }
        Ok(Self { dtype, granularity })
    }

    /// The quantized element type.
    pub const fn dtype(&self) -> QuantDType {
        self.dtype
    }

    /// Which elements share an affine map, and the maps.
    pub const fn granularity(&self) -> &Granularity {
        &self.granularity
    }

    /// The parameters of the transpose by `permutation` of a tensor of
    /// `shape`, as [`Granularity::transposed`] moves their maps.
    pub fn transposed(&self, shape: &Shape, permutation: &[Axis]) -> Option<Self> {
        let granularity = self.granularity.transposed(shape, permutation)?;
        Some(Self { dtype: self.dtype, granularity })
    }

    /// Whether every zero point is 0, so quantized zero is real zero.
    pub fn is_symmetric(&self) -> bool {
        self.granularity.maps().iter().all(|map| map.zero_point.0 == 0)
    }
}
