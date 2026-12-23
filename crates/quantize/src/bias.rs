//! Weight scales raised so a bias fits its integer grid, as ONNX Runtime's
//! `_adjust_weight_scale_for_int32_bias` raises them.
//!
//! A product sums its bias on the grid of its input's scale times its
//! weights' (D124, #312). A channel whose weights are nearly zero, such as
//! a channel batch-norm folding left dead, has so fine a grid that its bias
//! would overflow int32, so its weights' scale is raised until it fits.

use ptxc_core::Scale;
use ptxc_core::convert::f64_to_f32;

/// ONNX Runtime's margin over the smallest scale a bias fits.
const MARGIN: f64 = 1.0001;

/// The span of a symmetric int32 grid, `[-(2^31 - 1), 2^31 - 1]`.
const INT32_SPAN: f64 = 4_294_967_294.0;

/// Raises each channel's weight scale in `scales` whose product with
/// `input`, the activation's scale, is too fine for its `bias` value.
/// Scales are never zero (`Threshold::int8_scale`), so neither is a product.
pub(crate) fn raise_for_bias(scales: &mut [Scale], input: Scale, bias: &[f32]) {
    for (scale, &value) in scales.iter_mut().zip(bias) {
        let smallest = MARGIN * 2.0 * f64::from(value.abs()) / INT32_SPAN;
        let candidate = f64::from(input.get()) * f64::from(scale.get());
        if candidate < smallest {
            *scale = Scale::new(f64_to_f32(f64::from(scale.get()) * (smallest / candidate)));
        }
    }
}
