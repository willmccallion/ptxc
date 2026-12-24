//! `TensorScatter`.

use crate::builders::{
    FLOAT, INT64, assert_lines, fixed, import, int, line, model, node, string, text,
};

#[test]
fn a_scatter_defaults_to_a_linear_write_along_the_second_to_last_axis() {
    let scatter = |attrs| {
        let inputs = vec![
            fixed("c", FLOAT, &[2, 9, 4]),
            fixed("u", FLOAT, &[2, 3, 4]),
            fixed("s", INT64, &[2]),
        ];
        line(node("TensorScatter", &["c", "u", "s"], &["y"], attrs), inputs, vec![])
    };

    assert_lines(&[
        (scatter(vec![]), "tensor_scatter<axis=1, mode=linear> %c, %u, %s : f32[2, 9, 4]"),
        (
            scatter(vec![int("axis", 1), string("mode", "circular")]),
            "tensor_scatter<axis=1, mode=circular> %c, %u, %s : f32[2, 9, 4]",
        ),
    ]);
}

#[test]
fn a_scatter_without_indices_starts_every_sample_at_zero() {
    let inputs = vec![fixed("c", FLOAT, &[2, 9, 4]), fixed("u", FLOAT, &[2, 3, 4])];
    let scatter = node("TensorScatter", &["c", "u"], &["y"], vec![]);

    let text = text(&model(vec![scatter], inputs, vec![], vec![fixed("y", FLOAT, &[2, 9, 4])]));

    assert!(text.contains("const i64[2] [0, 0]"), "{text}");
}

#[test]
fn an_unknown_mode_is_unsupported() {
    let inputs = vec![fixed("c", FLOAT, &[2, 9, 4]), fixed("u", FLOAT, &[2, 3, 4])];
    let scatter = node("TensorScatter", &["c", "u"], &["y"], vec![string("mode", "mirrored")]);

    let error = import(&model(vec![scatter], inputs, vec![], vec![])).unwrap_err();

    assert!(error.to_string().contains("mode"), "{error}");
}
