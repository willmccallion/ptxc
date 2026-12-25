//! The maps of a grid: each element's scale and zero point, from constants or
//! from tables the stages read (D46, D178).

use super::NodeContext;
use crate::builder::{GroupBuilder, StageBuilder};
use crate::compose::f32;
use crate::error::LowerError;
use crate::precision::promote;
use crate::stage::{Binding, TableId};
use ptxc_core::{Axis, BlockSize, DType, Granularity, HostTensor, QuantParams, TensorData};
use ptxc_graph::ValueId;
use ptxc_loop::{ExprId, Scalar, TensorExpr};

/// Where a grid's scale and zero point come from: one map, inlined as
/// constants, or a map per index along some axes, read from tables.
pub(super) enum Maps {
    Single { scale: f32, zero_point: i64 },
    Tables { scale: TableId, zero_point: ZeroPoints, axes: Vec<TableAxis> },
}

/// The zero points of a grid with several maps.
#[derive(Clone, Copy)]
pub(super) enum ZeroPoints {
    /// Every one 0.
    Zero,
    /// One for each map.
    Table(TableId),
}

/// An axis of a grid's tables: the tensor's axis it follows, by element or
/// by block.
#[derive(Clone, Copy)]
pub(super) struct TableAxis {
    axis: Axis,
    block: Option<BlockSize>,
}

/// One element's map: its f32 scale and `i32` zero point.
pub(super) struct Map {
    pub(super) scale: TensorExpr,
    pub(super) zero_point: TensorExpr,
}

impl Maps {
    /// The maps of `params`, the grid `value` is on, as tables in `group` if
    /// there are several.
    pub(super) fn of(
        cx: &NodeContext<'_>,
        group: &mut GroupBuilder<'_>,
        (params, value): (&QuantParams, ValueId),
    ) -> Result<Self, LowerError> {
        let granularity = params.granularity();
        let shape = cx.graph.value(value).ty().shape();
        let axes = match granularity {
            Granularity::PerTensor(map) => {
                let (scale, zero_point) = (map.scale.get(), i64::from(map.zero_point.get()));
                return Ok(Self::Single { scale, zero_point });
            }
            Granularity::PerAxis { axis, .. } => vec![TableAxis { axis: *axis, block: None }],
            Granularity::PerBlock(blocks) => {
                let block_of = |axis| (axis == blocks.axis).then_some(blocks.block);
                let axes = shape.rank().axes();
                axes.map(|axis| TableAxis { axis, block: block_of(axis) }).collect()
            }
        };
        let misfit = || LowerError::Operands(cx.id);
        let maps_shape = granularity.maps_shape(shape).ok_or_else(misfit)?;
        let mut table = |elements| -> Result<TableId, LowerError> {
            let tensor = HostTensor::new(maps_shape.clone(), elements).map_err(|_| misfit())?;
            Ok(group.table(tensor))
        };
        let scale = table(scales(granularity).ok_or_else(misfit)?)?;
        let zero_point = if params.is_symmetric() {
            ZeroPoints::Zero
        } else {
            let zero_points = granularity.maps().iter().map(|map| map.zero_point.get());
            ZeroPoints::Table(table(zero_points.collect::<Vec<i32>>().into())?)
        };
        Ok(Self::Tables { scale, zero_point, axes })
    }

    /// The zero point of a single map, which a padded tap of a quantized
    /// convolution's input reads, so it centres to zero.
    pub(super) const fn single_zero_point(&self) -> Option<i64> {
        match *self {
            Self::Single { zero_point, .. } => Some(zero_point),
            Self::Tables { .. } => None,
        }
    }

    /// The map of the element whose index along each axis the maps vary
    /// along is `along(axis)`; a single map needs none.
    pub(super) fn at(
        &self,
        stage: &mut StageBuilder<'_>,
        along: impl Fn(Axis) -> Option<ExprId>,
    ) -> Option<Map> {
        Some(match self {
            Self::Single { scale, zero_point } => {
                Map { scale: f32(*scale), zero_point: int32(*zero_point)? }
            }
            Self::Tables { scale, zero_point, axes } => {
                let index = axes
                    .iter()
                    .map(|table| table.index(stage, along(table.axis)?))
                    .collect::<Option<Vec<ExprId>>>()?;
                let scale = stage.load(Binding::Table(*scale), index.clone());
                let zero_point = match zero_point {
                    ZeroPoints::Zero => int32(0)?,
                    ZeroPoints::Table(table) => stage.load(Binding::Table(*table), index).expr,
                };
                Map { scale: promote(scale.expr, scale.dtype), zero_point }
            }
        })
    }
}

impl TableAxis {
    /// The table's index at `element` along the tensor's axis.
    fn index(self, stage: &mut StageBuilder<'_>, element: ExprId) -> Option<ExprId> {
        let Some(block) = self.block else { return Some(element) };
        let block = stage.constant(i64::try_from(block.get()).ok()?);
        Some(stage.exprs().floor_div(element, block))
    }
}

/// The scales of `granularity`'s maps, in the type of [`scale_dtype`].
fn scales(granularity: &Granularity) -> Option<TensorData> {
    let scales = granularity.maps().iter().map(|map| map.scale.get()).collect();
    TensorData::rounded(scale_dtype(granularity), scales)
}

/// f32, or, where the maps are for blocks, bf16 or f16 if it holds every
/// scale: one for each 32 int4 weights is a fifth of what a product by them
/// reads in f32, and a ninth in 16 bits (D178).
fn scale_dtype(granularity: &Granularity) -> DType {
    let holds_all =
        |dtype: &DType| granularity.maps().iter().all(|map| map.scale.is_exact_in(*dtype));
    match granularity {
        Granularity::PerBlock(_) => {
            [DType::Bf16, DType::F16].into_iter().find(holds_all).unwrap_or(DType::F32)
        }
        Granularity::PerTensor(_) | Granularity::PerAxis { .. } => DType::F32,
    }
}

/// The `i32` constant `value`, if it is one.
pub(super) fn int32(value: i64) -> Option<TensorExpr> {
    Some(TensorExpr::Const(Scalar::int(DType::I32, value)?))
}
