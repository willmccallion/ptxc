use crate::{graph, run};
use ptxc_core::float::F16;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{Pass, PassReport, Simplify};
use ptxc_interp::Interpreter;

const ATTENTION: &str = "attention<layout=heads, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32>";

/// GPT-2's attention in miniature, 2 heads of 4: Q, K and V split from
/// one product, each split into heads and transposed, the output
/// transposed back and its heads merged.
fn split_heads() -> String {
    format!(
        "\
graph(%x: f16[1, 4, 24]) {{
  %q, %k, %v = split<axis=2, sizes=[8, 8, 8]> %x : f16[1, 4, 8], f16[1, 4, 8], f16[1, 4, 8]
  %0 = reshape<shape=[1, 4, 2, 4]> %q : f16[1, 4, 2, 4]
  %1 = reshape<shape=[1, 4, 2, 4]> %k : f16[1, 4, 2, 4]
  %2 = reshape<shape=[1, 4, 2, 4]> %v : f16[1, 4, 2, 4]
  %3 = transpose<permutation=[0, 2, 1, 3]> %0 : f16[1, 2, 4, 4]
  %4 = transpose<permutation=[0, 2, 1, 3]> %1 : f16[1, 2, 4, 4]
  %5 = transpose<permutation=[0, 2, 1, 3]> %2 : f16[1, 2, 4, 4]
  %6 = {ATTENTION} %3, %4, %5 : f16[1, 2, 4, 4]
  %7 = transpose<permutation=[0, 2, 1, 3]> %6 : f16[1, 4, 2, 4]
  %8 = reshape<shape=[1, 4, 8]> %7 : f16[1, 4, 8]
  return %8
}}
"
    )
}

#[test]
fn attention_transposed_from_and_back_to_sequence_major_is_sequence_major() {
    let (after, report) = run(&Simplify, &split_heads());

    assert_eq!(report, PassReport { changed: true });
    assert!(after.contains("attention<layout=sequence_major"), "{after}");
    assert!(!after.contains("transpose"), "{after}");
}

#[test]
fn a_key_transposed_twice_as_attention_fusion_leaves_it_is_merged_first() {
    let twice = split_heads().replace(
        "  %4 = transpose<permutation=[0, 2, 1, 3]> %1 : f16[1, 2, 4, 4]\n",
        "  %kt = transpose<permutation=[0, 2, 3, 1]> %1 : f16[1, 2, 4, 4]\n  %4 = transpose<permutation=[0, 1, 3, 2]> %kt : f16[1, 2, 4, 4]\n",
    );

    let (after, _) = run(&Simplify, &twice);

    assert!(after.contains("attention<layout=sequence_major"), "{after}");
}

#[test]
fn a_transposed_operand_read_elsewhere_keeps_the_heads_layout() {
    let shared = split_heads().replace("  return %8\n", "  return %8, %3\n");

    let (after, _) = run(&Simplify, &shared);

    assert!(after.contains("attention<layout=heads"), "{after}");
}

#[test]
fn an_operand_transposed_another_way_keeps_the_heads_layout() {
    let other = split_heads().replace(
        "  %3 = transpose<permutation=[0, 2, 1, 3]> %0 : f16[1, 2, 4, 4]\n",
        "  %3 = transpose<permutation=[0, 2, 3, 1]> %0 : f16[1, 2, 4, 4]\n",
    );

    let (after, report) = run(&Simplify, &other);

    assert_eq!(report, PassReport { changed: false });
    assert!(after.contains("attention<layout=heads"), "{after}");
}

#[test]
fn attention_already_sequence_major_between_transposes_is_left_as_it_is() {
    let sequence_major = ATTENTION.replace("layout=heads", "layout=sequence_major");
    let text = split_heads().replace(ATTENTION, &sequence_major);

    let (_, report) = run(&Simplify, &text);

    assert_eq!(report, PassReport { changed: false });
}

#[test]
fn masked_attention_transposed_from_sequence_major_keeps_its_mask() {
    let masked = ATTENTION.replace("mask=none, causality=causal", "mask=additive, causality=full");
    let text = split_heads()
        .replace("graph(%x: f16[1, 4, 24])", "graph(%x: f16[1, 4, 24], %m: f16[1, 1, 4, 4])")
        .replace(&format!("{ATTENTION} %3, %4, %5"), &format!("{masked} %3, %4, %5, %m"));

    let (after, report) = run(&Simplify, &text);

    assert_eq!(report, PassReport { changed: true });
    let attention = after.lines().find(|line| line.contains("attention<")).unwrap_or_default();
    assert!(attention.contains("layout=sequence_major, mask=additive"), "{after}");
    assert!(attention.ends_with(": f16[1, 4, 2, 4]") && attention.contains(", %m :"), "{after}");
}

#[test]
fn sequence_major_attention_computes_what_the_transposed_chain_did() {
    let text = split_heads();
    let mut rewritten = graph(&text);
    let _report = Simplify.run(&mut rewritten).unwrap();

    assert_eq!(halves(&rewritten), halves(&graph(&text)));
}

fn halves(graph: &Graph) -> Vec<u16> {
    let shape = Shape::new([1, 4, 24].map(Dim::new).to_vec()).unwrap();
    let values = (0..96_u16)
        .map(|k| F16::from_f32(f32::from(k % 11).mul_add(0.25, -1.0)))
        .collect::<Vec<_>>();
    let x = HostTensor::new(shape, TensorData::F16(values)).unwrap();
    let outputs = Interpreter::new(graph).evaluate(&[x]).unwrap();
    let TensorData::F16(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.iter().map(|value| value.to_bits()).collect()
}
