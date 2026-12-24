//! `Shuffle`: each lane of a warp takes a value from its partner, every
//! lane's read before any lane's write, as the hardware exchanges registers
//! in one step.

use super::RunError;
use super::grid::Block;
use super::warp::WARP;
use crate::expr::ExprId;
use crate::stmt::{BufferId, LanePartner, WARP_LANES};

impl Block<'_, '_> {
    /// Sets each active lane's `target` element to its `partner`'s `source`
    /// element; every lane of each warp must be active.
    pub(super) fn shuffle(
        &mut self,
        (target, source): ((BufferId, ExprId), (BufferId, ExprId)),
        partner: LanePartner,
        active: &[usize],
    ) -> Result<(), RunError> {
        self.each_warp(active, |block, lead| {
            let lanes = lead..lead + WARP;
            let mut values = Vec::with_capacity(WARP);
            for thread in lanes.clone() {
                let position = block.index(source.1, thread)?;
                values.push(block.load(source.0, position, thread)?);
            }
            for (lane, thread) in (0..WARP_LANES).zip(lanes) {
                let from = usize::try_from(partner.of(lane)).map_err(|_| RunError::Index)?;
                let value = values[from];
                let position = block.index(target.1, thread)?;
                block.store(target.0, position, value, thread)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use crate::interp::{RunError, execute, run};
    use crate::stmt::{Condition, LaneOffset, LanePartner, Stmt};
    use crate::test_kernels::shuffle_kernel;
    use ptxc_core::{HostTensor, Idx, TensorData};

    fn lanes() -> HostTensor {
        let values: Vec<f32> = (0..32_u16).map(f32::from).collect();
        HostTensor::vector(TensorData::F32(values))
    }

    #[test]
    fn each_lane_takes_the_value_of_the_lane_offset_above_or_its_own_past_the_last() {
        let mut warp = shuffle_kernel();
        let shuffle = warp.shuffle(warp.mine, 4);

        let outputs = run(&warp.with(shuffle), &[lanes()]).unwrap();

        let TensorData::F32(taken) = outputs[0].data() else { panic!() };
        let expected: Vec<f32> =
            (0..32_u16).map(|lane| f32::from(if lane < 28 { lane + 4 } else { lane })).collect();
        assert_eq!(taken, &expected);
    }

    #[test]
    fn a_butterfly_swaps_the_values_of_lanes_whose_numbers_differ_in_the_offsets_bits() {
        let mut warp = shuffle_kernel();
        let partner = LanePartner::Across(LaneOffset::new(5).unwrap());
        let shuffle = warp.shuffle_with(warp.mine, partner);

        let outputs = run(&warp.with(shuffle), &[lanes()]).unwrap();

        let TensorData::F32(taken) = outputs[0].data() else { panic!() };
        let expected: Vec<f32> = (0..32_u16).map(|lane| f32::from(lane ^ 5)).collect();
        assert_eq!(taken, &expected);
    }

    #[test]
    fn a_shuffle_some_lanes_of_a_warp_skip_is_refused() {
        // `run` verifies first, which refuses this; the interpreter refuses
        // it on its own too.
        let mut warp = shuffle_kernel();
        let shuffle = warp.shuffle(warp.mine, 4);
        let lane = warp.kernel.exprs.var(crate::expr::VarId::new(0));
        let half = warp.kernel.exprs.constant(16);
        let condition = Condition { index: lane, bound: half };
        let divergent = Stmt::If { condition, then: Box::new(shuffle), otherwise: None };

        assert_eq!(execute(&warp.with(divergent), &[lanes()]).err(), Some(RunError::PartialWarp));
    }
}
