//! The inputs a workload is measured on: fixed values of each input's type,
//! so every candidate of a workload sees the same.

use ptxc_core::float::{Bf16, F8E4M3Fn, F8E5M2, F16, Overflow};
use ptxc_core::{DType, TensorData};

/// The steps of the sine wave floats follow before they repeat.
const WAVE_STEPS: u16 = 4096;

/// The radians between neighbouring steps of the wave: irrational in
/// turns, so no two steps of one period share a value.
const WAVE_STEP_RADIANS: f32 = 0.731;

/// `count` elements of `dtype`: floats in [-1, 1] that neighbours do not
/// share, integers cycling through -7 to 7, and alternating booleans.
/// 64-bit integers, which a gather reads as indices, are all 0, an index
/// into any axis.
pub(crate) fn generated(dtype: DType, count: usize) -> TensorData {
    let floats = || {
        let steps = (0..WAVE_STEPS).cycle().take(count);
        steps.map(|step| (f32::from(step) * WAVE_STEP_RADIANS).sin())
    };
    let small = || (-7..=7_i8).cycle().take(count);
    match dtype {
        DType::F32 => TensorData::F32(floats().collect()),
        DType::F16 => TensorData::F16(floats().map(F16::from_f32).collect()),
        DType::Bf16 => TensorData::Bf16(floats().map(Bf16::from_f32).collect()),
        DType::F8E4M3Fn => TensorData::F8E4M3Fn(
            floats().map(|value| F8E4M3Fn::from_f32(value, Overflow::Saturate)).collect(),
        ),
        DType::F8E5M2 => TensorData::F8E5M2(
            floats().map(|value| F8E5M2::from_f32(value, Overflow::Saturate)).collect(),
        ),
        DType::I8 => TensorData::I8(small().collect()),
        DType::U8 => TensorData::U8(small().map(i8::unsigned_abs).collect()),
        DType::I32 => TensorData::I32(small().map(i32::from).collect()),
        DType::I64 => TensorData::I64(vec![0; count]),
        DType::Bool => TensorData::Bool([true, false].into_iter().cycle().take(count).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::generated;
    use ptxc_core::{DType, TensorData};

    #[test]
    fn every_type_generates_the_count_asked_for() {
        let types = [DType::F32, DType::F16, DType::Bf16, DType::F8E4M3Fn, DType::F8E5M2];
        let more = [DType::I8, DType::U8, DType::I32, DType::I64, DType::Bool];
        for dtype in types.into_iter().chain(more) {
            let data = generated(dtype, 37);

            assert_eq!(data.dtype(), dtype);
            assert_eq!(ptxc_core::with_tensor_data!(&data, elements => elements.len()), 37);
        }
    }

    #[test]
    fn floats_follow_a_sine_wave_that_repeats_every_4096_steps() {
        let TensorData::F32(floats) = generated(DType::F32, 5000) else { panic!() };

        assert_eq!(&floats[..3], &[0.0, 0.731_f32.sin(), 1.462_f32.sin()]);
        assert_eq!(floats[4096..4099], floats[..3]);
        assert!(floats.iter().all(|value| value.abs() <= 1.0));
        assert!(floats.windows(2).all(|pair| (pair[0] - pair[1]).abs() > 1e-6));
    }

    #[test]
    fn integers_cycle_from_minus_7_to_7_and_booleans_alternate() {
        let TensorData::I8(integers) = generated(DType::I8, 17) else { panic!() };
        let TensorData::Bool(booleans) = generated(DType::Bool, 3) else { panic!() };

        let expected: Vec<i8> = (-7..=7).chain([-7, -6]).collect();
        assert_eq!(integers, expected);
        assert_eq!(booleans, [true, false, true]);
    }
}
