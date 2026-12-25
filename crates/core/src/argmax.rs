//! `argmax`: where the greatest of some values is.

/// The values searched at a time. Only the block that holds the greatest is
/// gone through again for its place.
const BLOCK: usize = 1024;

/// The position of the greatest of `values`, the first of equal ones, as
/// PyTorch's `argmax` picks; `None` if there are none, or if any is NaN,
/// which compares neither above nor below the others.
pub fn argmax<T: Copy + Into<f32>>(values: &[T]) -> Option<usize> {
    let mut greatest: Option<(&[T], usize, f32)> = None;
    for (index, block) in values.chunks(BLOCK).enumerate() {
        let highest = maximum(block)?;
        if greatest.is_none_or(|(_, _, greatest)| highest > greatest) {
            greatest = Some((block, index * BLOCK, highest));
        }
    }
    let (block, start, greatest) = greatest?;
    let within = block.iter().position(|&value| value.into() >= greatest)?;
    Some(start + within)
}

/// The greatest of `values`, `None` if any is NaN. It goes through them all
/// whatever they are, which lets the compiler vectorize it.
fn maximum<T: Copy + Into<f32>>(values: &[T]) -> Option<f32> {
    let (mut maximum, mut has_nan) = (f32::NEG_INFINITY, false);
    for &value in values {
        let value = value.into();
        maximum = maximum.max(value);
        has_nan |= value.is_nan();
    }
    (!has_nan).then_some(maximum)
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, argmax};
    use crate::float::Bf16;

    #[test]
    fn the_greatest_value_is_found_wherever_it_is() {
        assert_eq!(argmax(&[3.0_f32, 1.0, 2.0]), Some(0));
        assert_eq!(argmax(&[-3.0_f32, -1.0, -2.0]), Some(1));
        assert_eq!(argmax(&[f32::NEG_INFINITY, 1.0e30, f32::INFINITY]), Some(2));
        assert_eq!(argmax(&[f32::NEG_INFINITY; 2]), Some(0));
        for at in [0, BLOCK - 1, BLOCK, 2 * BLOCK + 17] {
            let mut values = vec![Bf16::from_f32(-2.0); 2 * BLOCK + 18];
            values[at] = Bf16::from_f32(-1.5);
            assert_eq!(argmax(&values), Some(at));
        }
    }

    #[test]
    fn the_first_of_equal_values_is_taken() {
        assert_eq!(argmax(&[0.1_f32, 0.5, 0.5]), Some(1));
        assert_eq!(argmax(&[0.0_f32, -0.0]), Some(0));
        assert_eq!(argmax(&[-0.0_f32, 0.0]), Some(0));
        assert_eq!(argmax(&[1.0_f32; 2 * BLOCK]), Some(0));
    }

    #[test]
    fn nothing_is_greatest_of_no_values_or_of_any_with_a_nan() {
        assert_eq!(argmax::<f32>(&[]), None);
        for at in [0, 1, BLOCK + 39] {
            let mut values = [1.0_f32; BLOCK + 40];
            values[at] = f32::NAN;
            assert_eq!(argmax(&values), None);
        }
    }
}
