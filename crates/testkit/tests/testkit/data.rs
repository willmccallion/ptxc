//! Finding the workspace and its data.

use ptxc_testkit::data::{DataError, Export, Precision, onnx_node_tests, workspace_root};
use std::path::Path;

#[test]
fn the_workspace_root_is_found_from_a_member_crate() {
    let root = workspace_root().unwrap();

    assert!(root.join("crates").join("testkit").join("Cargo.toml").is_file(), "{}", root.display());
}

#[test]
fn the_node_tests_live_under_the_pinned_tag() {
    let expected =
        workspace_root().unwrap().join("data/onnx").join(ptxc_onnx_proto::ONNX_TAG).join("node");

    let path = match onnx_node_tests() {
        Ok(path) => path,
        Err(DataError::NotFetched { path, fetch }) => {
            assert_eq!(fetch, "cargo xtask fetch onnx-tests");
            path
        }
        Err(other) => panic!("{other}"),
    };

    assert_eq!(path, expected);
    assert!(Path::new(ptxc_onnx_proto::ONNX_TAG).to_string_lossy().starts_with('v'));
}

#[test]
fn a_missing_model_names_the_command_that_exports_it_in_its_precision() {
    for (precision, directory, option) in [
        (Precision::F32, "no-such-model", ""),
        (Precision::F16, "no-such-model-f16", " --dtype f16"),
    ] {
        let export = Export { model: "no-such-model", precision };

        let Err(DataError::NotFetched { path, fetch }) = ptxc_testkit::data::model(export) else {
            panic!()
        };

        assert!(
            path.ends_with(format!("data/models/{directory}/model.onnx")),
            "{}",
            path.display()
        );
        let expected = format!(
            "uv run --project baselines ptxc-baselines export --model no-such-model{option}"
        );
        assert_eq!(fetch, expected);
    }
}
