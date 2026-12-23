//! `Threshold`: the magnitude a symmetric quantization clips to, and the
//! int8 scale it gives, as ONNX Runtime's `compute_scale_zp` computes it.

use ptxc_core::Scale;
use ptxc_core::convert::f64_to_f32;

/// The largest int8 magnitude a symmetric grid uses: ONNX Runtime's
/// symmetric int8 range is [-127, 127], so zero sits on the grid's centre.
const INT8_SYMMETRIC_MAX: f64 = 127.0;

/// The magnitude a tensor's values are clipped to before rounding onto a
/// symmetric grid, `[-threshold, threshold]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Threshold(f32);

impl Threshold {
    /// The threshold `magnitude`, if it is finite and not negative.
    pub fn new(magnitude: f32) -> Option<Self> {
        (magnitude.is_finite() && magnitude >= 0.0).then_some(Self(magnitude))
    }

    /// The threshold.
    pub const fn get(self) -> f32 {
        self.0
    }

    /// This threshold times `fraction`, a share between zero and one, so
    /// still finite and not negative.
    pub(crate) fn times(self, fraction: f64) -> Self {
        Self(f64_to_f32(f64::from(self.0) * fraction.clamp(0.0, 1.0)))
    }

    /// The scale of the symmetric int8 grid spanning the threshold: its
    /// span over 254 steps, computed in f64 and stored in f32, or one if
    /// that underflows f32's normal range, as ONNX Runtime does.
    pub fn int8_scale(self) -> Scale {
        let scale = f64_to_f32(f64::from(self.0) / INT8_SYMMETRIC_MAX);
        Scale::new(if scale < f32::MIN_POSITIVE { 1.0 } else { scale })
    }
}
