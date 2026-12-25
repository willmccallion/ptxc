use crate::graph;
use ptxc_core::float::F16;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{
    CausalAttention, Dce, FuseAttention, Pass, PassManager, PassReport, Simplify,
};
use ptxc_interp::Interpreter;

/// The lowest finite f16, which an export adds to hide a key.
const HIDDEN: &str = "-65504.0";

/// Attention of `dtype` over 2 heads of 3 positions and size 4, as GPT-2's
/// export writes it, its scores plus the mask `mask` defines as `%m`.
fn attention_of(dtype: &str, mask: &str) -> String {
    format!(
        "\
graph(%q: {dtype}[1, 2, 3, 4], %k: {dtype}[1, 3, 2, 4], %v: {dtype}[1, 2, 3, 4], %x: {dtype}[1, 1, 3, 3]) {{
  %0 = const {dtype}[] [0.5]
{mask}
  %1 = transpose<permutation=[0, 2, 3, 1]> %k : {dtype}[1, 2, 4, 3]
  %2 = matmul %q, %1 : {dtype}[1, 2, 3, 3]
  %3 = mul %2, %0 : {dtype}[1, 2, 3, 3]
  %4 = add %3, %m : {dtype}[1, 2, 3, 3]
  %5 = softmax<axis=3> %4 : {dtype}[1, 2, 3, 3]
  %6 = matmul %5, %v : {dtype}[1, 2, 3, 4]
  return %6
}}
"
    )
}

/// f16 attention, as `attention_of` writes it.
fn attention(mask: &str) -> String {
    attention_of("f16", mask)
}

/// A constant f16 mask adding `values` row by row.
fn constant_mask(values: [&str; 9]) -> String {
    constant_mask_of("f16", &values)
}

/// A constant mask of `dtype` adding `values` row by row, over as many
/// keys as each of the 3 rows has values.
fn constant_mask_of(dtype: &str, values: &[&str]) -> String {
    let keys = values.len() / 3;
    format!("  %m = const {dtype}[1, 1, 3, {keys}] [{}]", values.join(", "))
}

/// The causal mask, hiding with `hidden`.
const fn causal(hidden: &str) -> [&str; 9] {
    ["0.0", hidden, hidden, "0.0", "0.0", hidden, "0.0", "0.0", "0.0"]
}

/// Attention fusion, causality, then what the compiler runs after them.
fn passes() -> PassManager {
    let passes: Vec<Box<dyn Pass>> =
        vec![Box::new(FuseAttention), Box::new(CausalAttention), Box::new(Simplify), Box::new(Dce)];
    PassManager::new(passes).verifying_each_pass()
}

fn tensor(dims: [u64; 4], seed: f32) -> HostTensor {
    let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
    let count = usize::try_from(shape.element_count().get()).unwrap();
    let values = std::iter::successors(Some(seed), |x| Some(x + 1.0))
        .take(count)
        .map(|x| F16::from_f32((x * 0.37).sin()))
        .collect();
    HostTensor::new(shape, TensorData::F16(values)).unwrap()
}

fn outputs(graph: &Graph) -> Vec<f32> {
    let inputs = [
        tensor([1, 2, 3, 4], 0.0),
        tensor([1, 3, 2, 4], 1.0),
        tensor([1, 2, 3, 4], 2.0),
        tensor([1, 1, 3, 3], 3.0),
    ];
    let outputs = Interpreter::new(graph).evaluate(&inputs).unwrap();
    let TensorData::F16(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.iter().map(|value| value.to_f32()).collect()
}

/// `text` through the passes, and its attention node printed.
fn fused(text: &str) -> (Graph, String) {
    let mut graph = graph(text);
    let _reports = passes().run(&mut graph).unwrap();
    let printed = ptxc_graph::text::print(&graph);
    let line = printed.lines().find(|line| line.contains("attention")).unwrap_or("").to_owned();
    (graph, line)
}

#[test]
fn a_constant_causal_mask_becomes_causal_attention_computing_the_same_values() {
    let text = attention(&constant_mask(causal(HIDDEN)));
    let expected = outputs(&graph(&text));

    let (causal, line) = fused(&text);

    assert!(line.contains("mask=none, causality=causal"), "{line}");
    for (actual, expected) in outputs(&causal).iter().zip(&expected) {
        assert!((actual - expected).abs() <= 2e-3, "{actual} {expected}");
    }
}

#[test]
fn a_causal_mask_computed_from_constants_is_recognised() {
    let mask = format!(
        "  %c = const bool[1, 1, 3, 3] [true, false, false, true, true, false, true, true, true]\n  \
         %z = const f16[] [0.0]\n  %h = const f16[] [{HIDDEN}]\n  \
         %m = where %c, %z, %h : f16[1, 1, 3, 3]"
    );

    let (_, line) = fused(&attention(&mask));

    assert!(line.contains("causality=causal"), "{line}");
}

#[test]
fn a_mask_hiding_by_less_than_the_lowest_value_stays_a_mask() {
    let (_, line) = fused(&attention(&constant_mask(causal("-10000.0"))));

    assert!(line.contains("mask=additive, causality=full"), "{line}");
}

#[test]
fn a_mask_showing_a_later_key_stays_a_mask() {
    let mut values = causal(HIDDEN);
    values[2] = "0.0";

    let (_, line) = fused(&attention(&constant_mask(values)));

    assert!(line.contains("mask=additive, causality=full"), "{line}");
}

#[test]
fn a_mask_read_from_an_input_stays_a_mask() {
    let (_, line) = fused(&attention("  %m = neg %x : f16[1, 1, 3, 3]"));

    assert!(line.contains("mask=additive, causality=full"), "{line}");
}

#[test]
fn causal_masks_hiding_by_their_type_s_lowest_value_are_recognised() {
    for (dtype, lowest) in [("f16", HIDDEN), ("f32", "-3.4028235e38"), ("bf16", "-3.3895314e38")] {
        let mut attention = graph(&fused_attention(Attention { dtype, lowest, ..HEADS }));

        let report = CausalAttention.run(&mut attention).unwrap();

        assert_eq!(report, PassReport { changed: true }, "{dtype}");
    }
}

#[test]
fn a_mask_adding_to_a_visible_key_stays_a_mask() {
    let mut values = causal(HIDDEN);
    values[4] = "1.0";

    let (_, line) = fused(&attention(&constant_mask(values)));

    assert!(line.contains("mask=additive, causality=full"), "{line}");
}

#[test]
fn a_mask_over_the_keys_alone_stays_a_mask() {
    let mask = "  %m = const f16[1, 1, 1, 3] [0.0, -65504.0, -65504.0]";

    let (_, line) = fused(&attention(mask));

    assert!(line.contains("mask=additive, causality=full"), "{line}");
}

/// A fused attention of 3 heads of 3 positions, its mask causal.
#[derive(Clone, Copy)]
struct Attention {
    dtype: &'static str,
    /// The value the mask hides later keys with.
    lowest: &'static str,
    layout: &'static str,
    causality: &'static str,
}

const HEADS: Attention =
    Attention { dtype: "f16", lowest: HIDDEN, layout: "heads", causality: "full" };

fn fused_attention(attention: Attention) -> String {
    let Attention { dtype, lowest, layout, causality } = attention;
    let mask = causal(lowest).join(", ");
    format!(
        "\
graph(%q: {dtype}[1, 3, 3, 4], %k: {dtype}[1, 3, 3, 4], %v: {dtype}[1, 3, 3, 4]) {{
  %0 = const {dtype}[1, 1, 3, 3] [{mask}]
  %1 = attention<layout={layout}, mask=additive, causality={causality}, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %q, %k, %v, %0 : {dtype}[1, 3, 3, 4]
  return %1
}}
"
    )
}

#[test]
fn only_full_attention_in_the_heads_layout_takes_its_mask_as_causality() {
    let cases = [
        Attention { layout: "sequence_major", ..HEADS },
        Attention { causality: "causal", ..HEADS },
    ];
    for attention in cases {
        let text = fused_attention(attention);
        let mut unchanged = graph(&text);

        let report = CausalAttention.run(&mut unchanged).unwrap();

        assert_eq!(report, PassReport { changed: false }, "{text}");
    }
}

#[test]
fn a_mask_that_layers_share_is_judged_by_each_ones_lengths() {
    let text = "\
graph(%x: f16[1, 1, 1, 4], %y: f16[1, 1, 2, 4]) {
  %0 = const f16[1, 1, 1, 1] [0.0]
  %1 = attention<layout=heads, mask=additive, causality=full, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %x, %x, %x, %0 : f16[1, 1, 1, 4]
  %2 = attention<layout=heads, mask=additive, causality=full, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %x, %x, %x, %0 : f16[1, 1, 1, 4]
  %3 = attention<layout=heads, mask=additive, causality=full, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %y, %y, %y, %0 : f16[1, 1, 2, 4]
  return %1, %2, %3
}
";
    let mut shared = graph(text);

    let _report = CausalAttention.run(&mut shared).unwrap();

    let printed = ptxc_graph::text::print(&shared);
    let layers: Vec<&str> = printed.lines().filter(|line| line.contains("= attention")).collect();
    assert_eq!(layers.len(), 3, "{printed}");
    for layer in layers {
        let reads_one_position = layer.contains("%x");
        assert_eq!(layer.contains("causality=causal"), reads_one_position, "{printed}");
    }
}
