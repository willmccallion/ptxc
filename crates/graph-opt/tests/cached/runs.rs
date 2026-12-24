//! A context read in runs of any lengths gives the logits it gives whole.

use proptest::collection;
use proptest::prelude::{ProptestConfig, Strategy, any, prop_assert, proptest};
use ptxc_core::{Dim, Evaluate, HostTensor, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{PassManager, cached};
use ptxc_interp::Interpreter;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::decoder::{CONTEXT, decoder};
use ptxc_testkit::reading::{Batch, FILLER, read_in_runs, row, whole_input};

/// `whole`'s form that reads `chunk` tokens.
fn cached_graph(whole: &Graph, chunk: usize) -> Graph {
    let graph = cached(whole, Dim::new(u64::try_from(chunk).unwrap())).unwrap();
    assert_eq!(graph.verify(), Ok(()));
    graph
}

/// `graph`'s caches before anything is read, of values a run must not see.
fn unread_caches(graph: &Graph) -> Vec<HostTensor> {
    let unread = |input| {
        let shape = graph.value(graph.inputs()[input]).ty().shape();
        let elements = usize::try_from(shape.element_count().get()).unwrap();
        HostTensor::new(shape.clone(), TensorData::F32(vec![1e3; elements])).unwrap()
    };
    graph.states().iter().map(|state| unread(state.input)).collect()
}

/// Tokens for each of `batch` sequences.
fn tokens(batch: usize) -> impl Strategy<Value = Batch> {
    let context = usize::try_from(CONTEXT).unwrap();
    collection::vec(collection::vec(0..FILLER, context), batch)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn a_context_read_in_runs_gives_the_logits_it_gives_whole(
        (tokens, chunk) in (1_usize..=2).prop_flat_map(|batch| (tokens(batch), 2_usize..=8)),
        lengths in collection::vec(1_usize..=8, 8),
        is_optimized in any::<bool>(),
    ) {
        let mut whole = decoder(u64::try_from(tokens.len()).unwrap());
        let expected = Interpreter::new(&whole).evaluate(&[whole_input(&tokens)]).unwrap();
        if is_optimized {
            let _reports = PassManager::standard().run(&mut whole).unwrap();
        }
        let [several, one] = [chunk, 1].map(|chunk| cached_graph(&whole, chunk));
        let mut caches = unread_caches(&one);

        let logits = read_in_runs((&tokens, chunk), &lengths, |reads, inputs| {
            let graph = if reads == 1 { &one } else { &several };
            let inputs = [inputs, &caches].concat();
            let mut outputs = Interpreter::new(graph).evaluate(&inputs).unwrap();
            caches = outputs.split_off(1);
            outputs.remove(0)
        });

        prop_assert!(!logits.is_empty());
        for (at, after) in logits {
            let tolerance = Tolerance::for_dtype(after.dtype());
            let close = compare(&after, &row(&expected[0], at), tolerance);
            prop_assert!(close.is_ok(), "after {at}: {}", close.unwrap_err());
        }
    }
}
