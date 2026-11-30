use crate::run;
use ptxc_graph_opt::{ChooseLayouts, PassReport};

const CHANGED: PassReport = PassReport { changed: true };
const UNCHANGED: PassReport = PassReport { changed: false };

/// `count` weights, as graph text's data.
fn weights(count: usize) -> String {
    let values: Vec<String> = (0..count).map(|k| format!("{}.0", k % 5)).collect();
    format!("[{}]", values.join(", "))
}

/// `x`, two channels, convolved into `channels`, through a ReLU, then
/// convolved into two, each convolution 1 by 1; `returned` the values
/// returned. `layouts` gives each of the weights, the first convolution,
/// the ReLU and the second's weights a layout suffix.
fn chain(channels: usize, returned: &str, layouts: [&str; 4]) -> String {
    let [w0, conv, relu, w1] = layouts;
    let one_by_one = "conv<groups=1, axes=[[1, 1, 0, 0], [1, 1, 0, 0]]>";
    format!(
        "\
graph(%x: f32[1, 2, 2, 2]) {{
  %0 = const f32[{channels}, 2, 1, 1]{w0} {}
  %1 = const f32[2, {channels}, 1, 1]{w1} {}
  %2 = {one_by_one} %x, %0 : f32[1, {channels}, 2, 2]{conv}
  %3 = relu %2 : f32[1, {channels}, 2, 2]{relu}
  %4 = {one_by_one} %3, %1 : f32[1, 2, 2, 2]
  return {returned}
}}
",
        weights(channels * 2),
        weights(2 * channels),
    )
}

const CHANNELS_LAST: &str = " channels_last";

#[test]
fn a_convolution_chain_is_stored_channels_last_up_to_the_graph_outputs() {
    let text = chain(8, "%4", [""; 4]);

    let (after, report) = run(&ChooseLayouts, &text);

    assert_eq!(after, chain(8, "%4", ["", CHANNELS_LAST, CHANNELS_LAST, CHANNELS_LAST]));
    assert_eq!(report, CHANGED);
}

#[test]
fn a_convolution_into_fewer_than_eight_channels_stays_row_major() {
    let text = chain(4, "%4", [""; 4]);

    let (after, report) = run(&ChooseLayouts, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}

#[test]
fn a_graph_output_stays_row_major_and_so_do_the_values_computed_from_it() {
    let text = chain(8, "%2, %4", [""; 4]);

    let (after, _) = run(&ChooseLayouts, &text);

    assert_eq!(after, chain(8, "%2, %4", ["", "", "", ""]));
}

#[test]
fn weights_a_graph_output_returns_stay_row_major() {
    let text = chain(8, "%4, %1", [""; 4]);

    let (after, _) = run(&ChooseLayouts, &text);

    assert_eq!(after, chain(8, "%4, %1", ["", CHANNELS_LAST, CHANNELS_LAST, ""]));
}

#[test]
fn a_graph_already_laid_out_is_left_as_it_is() {
    let text = chain(8, "%4", ["", CHANNELS_LAST, CHANNELS_LAST, CHANNELS_LAST]);

    let (after, report) = run(&ChooseLayouts, &text);

    assert_eq!(after, text);
    assert_eq!(report, UNCHANGED);
}
