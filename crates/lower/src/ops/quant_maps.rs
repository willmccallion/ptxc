//! The maps of a grid: each element's scale and zero point, from constants or
//! from tables the stages read (D46).

use super::NodeContext;
use crate::builder::{GroupBuilder, StageBuilder};
use crate::compose::f32;
use crate::error::LowerError;
use crate::stage::{Binding, TableId};
use ptxc_core::{Axis, BlockSize, DType, Granularity, HostTensor, QuantParams};
use ptxc_graph::ValueId;
use ptxc_loop::{ExprId, Scalar, TensorExpr};

/// Where a grid's scale and zero point come from: one map, inlined as
/// constants, or a map per index along some axes, read from tables.
pub(super) enum Maps {
    Single { scale: f32, zero_point: i64 },
    Tables { scale: TableId, zero_point: TableId, axes: Vec<TableAxis> },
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
        let maps = granularity.maps();
        let scales: Vec<f32> = maps.iter().map(|map| map.scale.get()).collect();
        let zero_points: Vec<i32> = maps.iter().map(|map| map.zero_point.get()).collect();
        let misfit = || LowerError::Operands(cx.id);
        let maps_shape = granularity.maps_shape(shape).ok_or_else(misfit)?;
        let mut table = |elements| -> Result<TableId, LowerError> {
            let tensor = HostTensor::new(maps_shape.clone(), elements).map_err(|_| misfit())?;
            Ok(group.table(tensor))
        };
        Ok(Self::Tables {
            scale: table(scales.into())?,
            zero_point: table(zero_points.into())?,
            axes,
        })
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
            Self::Single { scale, zero_point } => Map {
                scale: f32(*scale),
                zero_point: TensorExpr::Const(Scalar::int(DType::I32, *zero_point)?),
            },
            Self::Tables { scale, zero_point, axes } => {
                let index = axes
                    .iter()
                    .map(|table| table.index(stage, along(table.axis)?))
                    .collect::<Option<Vec<ExprId>>>()?;
                Map {
                    scale: stage.load(Binding::Table(*scale), index.clone()).expr,
                    zero_point: stage.load(Binding::Table(*zero_point), index).expr,
                }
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
