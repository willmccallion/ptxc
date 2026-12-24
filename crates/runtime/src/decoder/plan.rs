//! Which runs read a prompt: the mix of programs, each reading a fixed
//! number of tokens, that costs least.

/// What a run costs besides its tokens, in tokens' worth of time: a run of
/// 512 of Qwen3-0.6B takes about two and a half times one of 128.
// NOTE: `TensorRT-LLM` takes a prompt of any length in one run of dynamic
// shape. ptxc's shapes are fixed (D3), so a prompt is made up of runs, and
// this estimate stands in for timing them, so one prompt always takes the
// same runs.
const RUN_OVERHEAD: usize = 128;

/// One run of a prompt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Run {
    /// Which program makes it.
    pub(super) reader: usize,
    /// The prompt's tokens it reads, the rest of its chunk filled.
    pub(super) tokens: usize,
}

/// The first run of the cheapest way to read some last tokens of a prompt.
#[derive(Clone, Copy)]
struct Step {
    /// What it and the runs after it cost.
    cost: usize,
    run: Run,
}

/// The cheapest runs, in order, that read `tokens` by programs reading
/// `chunks` tokens each, longest first, none reaching past the `room` left
/// in the context; `None` if no runs do. Of equal ones, those that read more
/// tokens first.
pub(super) fn plan(chunks: &[usize], tokens: usize, room: usize) -> Option<Vec<Run>> {
    let spare = room.checked_sub(tokens)?;
    let mut steps: Vec<Option<Step>> = vec![None; tokens + 1];
    for left in 1..=tokens {
        steps[left] = cheapest(chunks, (left, left + spare), &steps);
    }
    let (mut left, mut runs) = (tokens, Vec::new());
    while left > 0 {
        let run = steps[left]?.run;
        left -= run.tokens;
        runs.push(run);
    }
    Some(runs)
}

/// The cheapest first run over the last `left` tokens with `room` positions
/// to write, given the `steps` for fewer.
fn cheapest(
    chunks: &[usize],
    (left, room): (usize, usize),
    steps: &[Option<Step>],
) -> Option<Step> {
    let fitting = chunks.iter().enumerate().filter(|&(_, &chunk)| chunk <= room);
    let from = |(reader, &chunk): (usize, &usize)| {
        let tokens = chunk.min(left);
        let after = match left - tokens {
            0 => 0,
            rest => steps[rest]?.cost,
        };
        Some(Step { cost: chunk + RUN_OVERHEAD + after, run: Run { reader, tokens } })
    };
    fitting.filter_map(from).min_by_key(|step| step.cost)
}

#[cfg(test)]
mod tests {
    use super::{RUN_OVERHEAD, Run, plan};

    const CHUNKS: [usize; 4] = [2048, 512, 128, 1];

    /// The chunk and tokens of each run `plan` gives.
    fn planned(tokens: usize, room: usize) -> Option<Vec<(usize, usize)>> {
        let runs = plan(&CHUNKS, tokens, room)?;
        Some(runs.iter().map(|&Run { reader, tokens }| (CHUNKS[reader], tokens)).collect())
    }

    /// The least any order of runs over `tokens` costs, by trying them all.
    fn least(tokens: usize, room: usize) -> usize {
        let chunks = [8, 4, 1].into_iter().filter(|&chunk| chunk <= room);
        let costs = chunks.map(|chunk| {
            let read = chunk.min(tokens);
            let after = if read == tokens { 0 } else { least(tokens - read, room - read) };
            chunk + RUN_OVERHEAD + after
        });
        costs.min().unwrap()
    }

    #[test]
    fn a_prompt_of_a_programs_length_takes_one_run_of_it() {
        for chunk in CHUNKS {
            assert_eq!(planned(chunk, 4096), Some(vec![(chunk, chunk)]));
        }
    }

    #[test]
    fn a_prompt_between_lengths_takes_the_cheaper_of_filling_a_chunk_and_mixing() {
        assert_eq!(planned(2, 4096), Some(vec![(128, 2)]));
        assert_eq!(planned(200, 4096), Some(vec![(128, 128), (128, 72)]));
        assert_eq!(planned(300, 4096), Some(vec![(512, 300)]));
        assert_eq!(planned(600, 4096), Some(vec![(512, 512), (128, 88)]));
        assert_eq!(planned(1500, 4096), Some(vec![(512, 512), (512, 512), (512, 476)]));
        assert_eq!(planned(1900, 4096), Some(vec![(2048, 1900)]));
    }

    #[test]
    fn a_run_whose_filler_would_pass_the_contexts_end_is_not_taken() {
        assert_eq!(planned(300, 512), Some(vec![(512, 300)]));
        assert_eq!(planned(300, 511), Some(vec![(128, 128), (128, 128), (128, 44)]));
        assert_eq!(planned(3, 3), Some(vec![(1, 1); 3]));
    }

    #[test]
    fn a_prompt_longer_than_its_room_has_no_plan_and_an_empty_one_no_runs() {
        assert_eq!(planned(4, 3), None);
        assert_eq!(planned(0, 0), Some(vec![]));
        assert_eq!(plan(&[2], 1, 1), None);
    }

    #[test]
    fn no_other_runs_cost_less() {
        let chunks = [8, 4, 1];
        for tokens in 1..=20 {
            for room in [tokens, tokens + 1, tokens + 3, 40] {
                let runs = plan(&chunks, tokens, room).unwrap();
                let cost: usize = runs.iter().map(|run| chunks[run.reader] + RUN_OVERHEAD).sum();
                assert_eq!(cost, least(tokens, room), "{tokens} tokens in {room}");
                assert_eq!(runs.iter().map(|run| run.tokens).sum::<usize>(), tokens);
            }
        }
    }
}
