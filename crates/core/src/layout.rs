//! `Layout`: the order a tensor's elements are stored in, apart from its
//! shape, as XLA's layouts are (D92).

use crate::shape::{Axis, Rank, Shape, ShapeError};
use crate::tensor::{HostTensor, TensorData, TensorError};
use crate::with_tensor_data;
use std::borrow::Cow;
use thiserror::Error;

/// How a tensor's elements are ordered in memory. A tensor's shape, and the
/// coordinates an op reads it at, are the same in every layout; only where
/// each element is stored differs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Layout {
    /// The last axis varies fastest, as ONNX stores every tensor.
    RowMajor,
    /// Axis 1, a convolution's channels, varies fastest, then the axes from
    /// 2 on, then axis 0: NHWC for an NCHW tensor, as cuDNN's channels-last.
    ChannelsLast,
}

/// Why a tensor cannot be arranged in a layout.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LayoutError {
    /// The tensor has more elements than the host can index.
    #[error("the tensor is too large to reorder on the host")]
    TooLarge,
    /// The reordered shape is not a shape, which cannot happen to a valid
    /// tensor's.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// The reordered data does not fill the reordered shape, which cannot
    /// happen to a valid tensor's.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

impl Layout {
    /// The axes of a tensor of `rank`, from the one varying slowest in memory
    /// to the one varying fastest. Under three axes, axis 1, if there is one,
    /// is the last anyway, so channels-last stores such a tensor row-major.
    pub fn memory_order(self, rank: Rank) -> Vec<Axis> {
        let axes = rank.axes();
        match self {
            Self::ChannelsLast if rank.get() >= 3 => {
                let (batch, channels) = (Axis::new(0), Axis::new(1));
                let spatial = axes.skip(2);
                std::iter::once(batch).chain(spatial).chain(std::iter::once(channels)).collect()
            }
            Self::RowMajor | Self::ChannelsLast => axes.collect(),
        }
    }

    /// `tensor`'s elements in the order this layout stores them, under the
    /// shape of its axes in that order: `[N, H, W, C]` for an `[N, C, H, W]`
    /// tensor in channels-last, and `tensor` itself where that order is
    /// row-major.
    pub fn arrange(self, tensor: &HostTensor) -> Result<Cow<'_, HostTensor>, LayoutError> {
        let dims = tensor.shape().dims();
        let order = self.memory_order(Rank::new(dims.len()));
        if is_row_major(&order) {
            return Ok(Cow::Borrowed(tensor));
        }
        Ok(Cow::Owned(permuted(tensor, &order)?))
    }

    /// The inverse of [`Self::arrange`]: `stored`, the elements of a tensor
    /// of `shape` in the order this layout stores them, back in row-major
    /// order under `shape`.
    pub fn restore(self, stored: TensorData, shape: &Shape) -> Result<HostTensor, LayoutError> {
        let dims = shape.dims();
        let order = self.memory_order(Rank::new(dims.len()));
        if is_row_major(&order) {
            return Ok(HostTensor::new(shape.clone(), stored)?);
        }
        let extents: Vec<usize> = order
            .iter()
            .map(|axis| {
                usize::try_from(dims[axis.index()].get()).map_err(|_| LayoutError::TooLarge)
            })
            .collect::<Result<_, _>>()?;
        let mut inverse = vec![Axis::new(0); order.len()];
        for (position, axis) in order.iter().enumerate() {
            inverse[axis.index()] = Axis::new(position);
        }
        let data: TensorData = with_tensor_data!(&stored, values => {
            reordered(values, &extents, &inverse).into()
        });
        Ok(HostTensor::new(shape.clone(), data)?)
    }
}

impl HostTensor {
    /// The transpose of each of the tensor's matrices: its last two axes
    /// swapped. A tensor of fewer axes is returned as it is.
    pub fn matrices_transposed(&self) -> Result<Cow<'_, Self>, LayoutError> {
        let mut order: Vec<Axis> = self.shape().rank().axes().collect();
        let [.., rows, columns] = order.as_mut_slice() else { return Ok(Cow::Borrowed(self)) };
        std::mem::swap(rows, columns);
        Ok(Cow::Owned(permuted(self, &order)?))
    }
}

/// `tensor` with its axes in `order`, a permutation of them.
fn permuted(tensor: &HostTensor, order: &[Axis]) -> Result<HostTensor, LayoutError> {
    let dims = tensor.shape().dims();
    let extents: Vec<usize> = dims
        .iter()
        .map(|dim| usize::try_from(dim.get()).map_err(|_| LayoutError::TooLarge))
        .collect::<Result<_, _>>()?;
    let shape = Shape::new(order.iter().map(|axis| dims[axis.index()]).collect())?;
    let data: TensorData = with_tensor_data!(tensor.data(), values => {
        reordered(values, &extents, order).into()
    });
    Ok(HostTensor::new(shape, data)?)
}

/// `elements`, one for each index of a row-major tensor of `shape`, in the
/// order of its transpose by `permutation`; `None` if there are more or
/// fewer.
pub(crate) fn transposed_elements<T: Copy>(
    elements: &[T],
    shape: &Shape,
    permutation: &[Axis],
) -> Option<Vec<T>> {
    let extents = shape.dims().iter().map(|dim| usize::try_from(dim.get()).ok());
    let extents = extents.collect::<Option<Vec<usize>>>()?;
    let fills = extents.iter().product::<usize>() == elements.len();
    fills.then(|| reordered(elements, &extents, permutation))
}

/// Whether `order`, axes from slowest to fastest, is row-major.
fn is_row_major(order: &[Axis]) -> bool {
    order.iter().enumerate().all(|(position, axis)| axis.index() == position)
}

/// `values`, a row-major tensor of `extents`, read in `order` of its axes,
/// slowest first.
fn reordered<T: Copy>(values: &[T], extents: &[usize], order: &[Axis]) -> Vec<T> {
    let mut strides = vec![1; extents.len()];
    for axis in (0..extents.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * extents[axis + 1];
    }
    let read: Vec<Loop> = order
        .iter()
        .map(|axis| Loop { extent: extents[axis.index()], stride: strides[axis.index()] })
        .collect();
    let mut found = values.to_vec();
    if !values.is_empty() {
        read_into(&mut found, values, &read);
    }
    found
}

/// One loop of a read: how many steps it takes, and how many elements each
/// moves on by.
#[derive(Clone, Copy)]
struct Loop {
    extent: usize,
    stride: usize,
}

/// Fills `found`, of an element for each iteration of `loops`, outermost
/// first, with those they reach in `values`. No loop is empty.
fn read_into<T: Copy>(found: &mut [T], values: &[T], loops: &[Loop]) {
    match *loops {
        [] => found[0] = values[0],
        [along] => read_run(found, values, along.stride),
        [rows, columns] => read_plane(found, values, [rows, columns]),
        [outer, ref inner @ ..] => {
            let length = found.len() / outer.extent;
            for (at, part) in found.chunks_exact_mut(length).enumerate() {
                read_into(part, &values[at * outer.stride..], inner);
            }
        }
    }
}

/// Fills `found` with every `stride`th of `values`.
fn read_run<T: Copy>(found: &mut [T], values: &[T], stride: usize) {
    for (to, &from) in found.iter_mut().zip(values.iter().step_by(stride)) {
        *to = from;
    }
}

/// The rows and columns of a plane read at a time. Rows of a matrix read
/// along its columns share cache lines, which are still there for the next
/// row of so small a block.
const BLOCK: usize = 16;

/// [`read_into`] of two loops, block by block.
fn read_plane<T: Copy>(found: &mut [T], values: &[T], [rows, columns]: [Loop; 2]) {
    for band in (0..rows.extent).step_by(BLOCK) {
        for start in (0..columns.extent).step_by(BLOCK) {
            let end = columns.extent.min(start + BLOCK);
            for row in band..rows.extent.min(band + BLOCK) {
                let to = row * columns.extent;
                let from = row * rows.stride + start * columns.stride;
                read_run(&mut found[to + start..to + end], &values[from..], columns.stride);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]
mod tests {
    use super::Layout;
    use crate::{Axis, Dim, HostTensor, Rank, Shape, TensorData};
    use std::borrow::Cow;

    fn tensor(dims: &[u64], values: Vec<i32>) -> HostTensor {
        let shape = Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
        HostTensor::new(shape, TensorData::from(values)).unwrap()
    }

    fn axes(indices: &[usize]) -> Vec<Axis> {
        indices.iter().copied().map(Axis::new).collect()
    }

    #[test]
    fn channels_last_stores_the_channel_axis_fastest_then_the_spatial_ones_in_order() {
        assert_eq!(Layout::ChannelsLast.memory_order(Rank::new(4)), axes(&[0, 2, 3, 1]));
        assert_eq!(Layout::ChannelsLast.memory_order(Rank::new(3)), axes(&[0, 2, 1]));
        assert_eq!(Layout::RowMajor.memory_order(Rank::new(4)), axes(&[0, 1, 2, 3]));
    }

    #[test]
    fn under_three_axes_channels_last_is_row_major() {
        for rank in 0..3 {
            let rank = Rank::new(rank);
            assert_eq!(
                Layout::ChannelsLast.memory_order(rank),
                Layout::RowMajor.memory_order(rank)
            );
        }
    }

    #[test]
    fn an_nchw_tensor_arranged_channels_last_is_its_nhwc_transpose() {
        // N = 1, C = 2, H = 2, W = 3: channel 0 holds 0..6, channel 1 holds 10..16.
        let nchw = tensor(&[1, 2, 2, 3], vec![0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]);

        let nhwc = Layout::ChannelsLast.arrange(&nchw).unwrap();

        assert_eq!(nhwc.shape().dims(), [1, 2, 3, 2].map(Dim::new));
        let TensorData::I32(values) = nhwc.data() else { panic!() };
        assert_eq!(values, &[0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15]);
    }

    #[test]
    fn a_tensor_already_in_its_layouts_order_is_neither_copied_nor_reordered() {
        let original = tensor(&[2, 3, 1], vec![1, 2, 3, 4, 5, 6]);
        let matrix = tensor(&[2, 3], vec![1, 2, 3, 4, 5, 6]);

        let row_major = Layout::RowMajor.arrange(&original).unwrap();
        let channels_last = Layout::ChannelsLast.arrange(&matrix).unwrap();

        assert!(matches!(row_major, Cow::Borrowed(_)));
        assert!(matches!(channels_last, Cow::Borrowed(_)));
    }

    #[test]
    fn restoring_an_arrangement_gives_back_the_tensor() {
        for dims in [&[2, 3, 2, 2][..], &[1, 4, 3], &[2, 3]] {
            let count = usize::try_from(dims.iter().product::<u64>()).unwrap();
            let original = tensor(dims, (0..i32::try_from(count).unwrap()).collect());

            let arranged = Layout::ChannelsLast.arrange(&original).unwrap();
            let stored = arranged.data().clone();
            let restored = Layout::ChannelsLast.restore(stored, original.shape()).unwrap();

            assert_eq!(restored.shape(), original.shape());
            let (TensorData::I32(a), TensorData::I32(b)) = (restored.data(), original.data())
            else {
                panic!()
            };
            assert_eq!(a, b, "{dims:?}");
        }
    }

    #[test]
    fn a_batch_of_two_keeps_each_image_whole() {
        // N = 2, C = 2, H = 1, W = 2.
        let nchw = tensor(&[2, 2, 1, 2], vec![0, 1, 2, 3, 10, 11, 12, 13]);

        let nhwc = Layout::ChannelsLast.arrange(&nchw).unwrap();

        let TensorData::I32(values) = nhwc.data() else { panic!() };
        assert_eq!(values, &[0, 2, 1, 3, 10, 12, 11, 13]);
    }

    #[test]
    fn transposing_matrices_swaps_the_last_two_axes_of_each() {
        let pair = tensor(&[2, 2, 3], (0..12).collect());

        let transposed = pair.matrices_transposed().unwrap();

        assert_eq!(transposed.shape().dims(), [2, 3, 2].map(Dim::new));
        let TensorData::I32(values) = transposed.data() else { panic!() };
        assert_eq!(values, &[0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn a_matrix_of_many_blocks_and_a_part_of_one_is_transposed_whole() {
        let (rows, columns) = (37, 50);
        let matrix = tensor(&[2, 37, 50], (0..2 * rows * columns).collect());

        let transposed = matrix.matrices_transposed().unwrap();

        let of = |matrix: i32| {
            (0..columns).flat_map(move |column| {
                (0..rows).map(move |row| (matrix * rows + row) * columns + column)
            })
        };
        let expected: Vec<i32> = (0..2).flat_map(of).collect();
        let TensorData::I32(values) = transposed.data() else { panic!() };
        assert_eq!(values, &expected);
    }

    #[test]
    fn an_empty_matrix_transposes_to_an_empty_one() {
        let transposed = tensor(&[0, 3], vec![]);

        let transposed = transposed.matrices_transposed().unwrap();

        assert_eq!(transposed.shape().dims(), [3, 0].map(Dim::new));
    }

    #[test]
    fn a_vector_has_no_matrices_to_transpose() {
        let vector = tensor(&[3], vec![1, 2, 3]);

        assert!(matches!(vector.matrices_transposed().unwrap(), Cow::Borrowed(_)));
    }
}
