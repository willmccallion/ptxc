use crate::run;
use ptxc_graph_opt::{PadConvChannels, PassReport};

const CHANGED: PassReport = PassReport { changed: true };
const UNCHANGED: PassReport = PassReport { changed: false };

const ONE_BY_ONE: &str = "axes=[[1, 1, 0, 0], [1, 1, 0, 0]]";

/// `x` of `channels` channels of `dtype` convolved 1 by 1 into `outputs`
/// channels, in `groups` groups, by the constant weights `weights`.
fn conv(dtype: &str, [channels, outputs, groups]: [usize; 3], weights: &str) -> String {
    let per_group = channels / groups;
    format!(
        "\
graph(%x: {dtype}[1, {channels}, 2, 2]) {{
  %0 = const {dtype}[{outputs}, {per_group}, 1, 1] {weights}
  %1 = conv<groups={groups}, {ONE_BY_ONE}> %x, %0 : {dtype}[1, {outputs}, 2, 2]
  return %1
}}
"
    )
}

/// An FP8 convolution of three channels into an f32 result, its weights
/// on the grid `weights`.
fn fp8_conv(weights: &str) -> String {
    let grids = format!("input=[f8e4m3fn, [0.5, 0]], weights={weights}, result=f32");
    format!(
        "\
graph(%x: f8e4m3fn[1, 3, 2, 2]) {{
  %0 = const f8e4m3fn[2, 3, 1, 1] [1.0, 2.0, 3.0, 4.0, 0.5, 6.0]
  %1 = qconv<groups=1, {ONE_BY_ONE}, {grids}> %x, %0 : f32[1, 2, 2, 2]
  return %1
}}
"
    )
}

const FP8_WEIGHTS: &str = "[f8e4m3fn, [0.25, 0]]";

const SIX_WEIGHTS: &str = "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]";

#[test]
fn three_f16_channels_are_padded_to_four_with_zero_weights() {
    let text = conv("f16", [3, 2, 1], SIX_WEIGHTS);

    let (after, report) = run(&PadConvChannels, &text);

    let expected = format!(
        "\
graph(%x: f16[1, 3, 2, 2]) {{
  %0 = const f16[] [0.0]
  %1 = const f16[2, 4, 1, 1] [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]
  %2 = pad<mode=constant, pads=[[0, 0], [0, 1], [0, 0], [0, 0]]> %x, %0 : f16[1, 4, 2, 2]
  %3 = conv<groups=1, {ONE_BY_ONE}> %2, %1 : f16[1, 2, 2, 2]
  return %3
}}
"
    );
    assert_eq!(after, expected);
    assert_eq!(report, CHANGED);
}

#[test]
fn an_fp8_convolution_whose_zero_points_are_zero_is_padded() {
    let text = fp8_conv(FP8_WEIGHTS);

    let (after, report) = run(&PadConvChannels, &text);

    let grids = "input=[f8e4m3fn, [0.5, 0]], weights=[f8e4m3fn, [0.25, 0]], result=f32";
    let expected = format!(
        "\
graph(%x: f8e4m3fn[1, 3, 2, 2]) {{
  %0 = const f8e4m3fn[] [0.0]
  %1 = const f8e4m3fn[2, 4, 1, 1] [1.0, 2.0, 3.0, 0.0, 4.0, 0.5, 6.0, 0.0]
  %2 = pad<mode=constant, pads=[[0, 0], [0, 1], [0, 0], [0, 0]]> %x, %0 : f8e4m3fn[1, 4, 2, 2]
  %3 = qconv<groups=1, {ONE_BY_ONE}, {grids}> %2, %1 : f32[1, 2, 2, 2]
  return %3
}}
"
    );
    assert_eq!(after, expected);
    assert_eq!(report, CHANGED);
}

#[test]
fn f32_channels_are_whole_words_and_stay_unpadded() {
    let text = conv("f32", [3, 2, 1], SIX_WEIGHTS);

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn four_f16_channels_are_whole_words_and_stay_unpadded() {
    let text = conv("f16", [4, 2, 1], "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]");

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn a_grouped_convolution_stays_unpadded() {
    let text = conv("f16", [3, 3, 3], "[1.0, 2.0, 3.0]");

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn weights_computed_at_run_time_stay_unpadded() {
    let text = format!(
        "\
graph(%x: f16[1, 3, 2, 2], %w: f16[2, 3, 1, 1]) {{
  %0 = conv<groups=1, {ONE_BY_ONE}> %x, %w : f16[1, 2, 2, 2]
  return %0
}}
"
    );

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn a_quantized_convolution_with_a_nonzero_zero_point_stays_unpadded() {
    let grids = "input=[u8, [0.5, 128]], weights=[i8, [0.25, 0]], output=[u8, [1.0, 10]]";
    let text = format!(
        "\
graph(%x: u8[1, 3, 2, 2]) {{
  %0 = const i8[2, 3, 1, 1] [1, 2, 3, 4, 5, 6]
  %1 = qconv<groups=1, {ONE_BY_ONE}, {grids}> %x, %0 : u8[1, 2, 2, 2]
  return %1
}}
"
    );

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn fp8_weights_mapped_per_output_channel_with_zero_zero_points_are_padded() {
    let text = fp8_conv("[f8e4m3fn, 0, [[0.25, 0], [0.5, 0]]]");

    let (after, report) = run(&PadConvChannels, &text);

    assert!(after.contains("pad<"), "{after}");
    assert_eq!(report, CHANGED);
}

#[test]
fn weights_with_a_nonzero_zero_point_for_one_output_channel_stay_unpadded() {
    let grids =
        "input=[u8, [0.5, 0]], weights=[i8, 0, [[0.25, 0], [0.5, 1]]], output=[u8, [1.0, 10]]";
    let text = format!(
        "\
graph(%x: u8[1, 3, 2, 2]) {{
  %0 = const i8[2, 3, 1, 1] [1, 2, 3, 4, 5, 6]
  %1 = qconv<groups=1, {ONE_BY_ONE}, {grids}> %x, %0 : u8[1, 2, 2, 2]
  return %1
}}
"
    );

    let (after, report) = run(&PadConvChannels, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}
