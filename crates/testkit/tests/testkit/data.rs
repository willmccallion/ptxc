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
fn a_missing_model_names_the_command_that_makes_it_in_its_precision() {
    for (precision, directory, command) in [
        (Precision::F32, "no-such-model", "export --model no-such-model"),
        (Precision::F16, "no-such-model-f16", "export --model no-such-model --dtype f16"),
        (Precision::Bf16, "no-such-model-bf16", "export --model no-such-model --dtype bf16"),
        (Precision::Int8, "no-such-model-int8", "quantize --model no-such-model --dtype int8"),
        (Precision::Fp8, "no-such-model-fp8", "quantize --model no-such-model --dtype fp8"),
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
        let expected = format!("uv run --project baselines ptxc-baselines {command}");
        assert_eq!(fetch, expected);
    }
}

#[test]
fn a_missing_weights_only_model_is_quantized_by_ptxc_from_its_float_export() {
    let int4 = "int4 --calibration data/inputs/wikitext-2-train-qwen3-window1024-128-batch1 \
                --dim batch=1 --dim sequence=1024";
    for (precision, float, weights) in [
        (Precision::F32Int8, "no-such-model", "int8"),
        (Precision::Bf16Int8, "no-such-model-bf16", "int8"),
        (Precision::Bf16Int4, "no-such-model-bf16", int4),
    ] {
        let export = Export { model: "no-such-model", precision };

        let Err(DataError::NotFetched { fetch, .. }) = ptxc_testkit::data::model(export) else {
            panic!()
        };

        let expected = format!(
            "cargo run --release -p ptxc-cli -- quantize data/models/{float}/model.onnx \
             --weights-only {weights} -o data/models/{}/model.onnx",
            export.name()
        );
        assert_eq!(fetch, expected);
    }
}

#[test]
fn a_quantized_model_s_float_export_is_the_one_its_weights_come_from() {
    let float = |precision| Export { model: "qwen3", precision }.float().name();

    assert_eq!([Precision::F32, Precision::Bf16].map(float), ["qwen3", "qwen3-bf16"]);
    assert_eq!([Precision::Int8, Precision::Fp8].map(float), ["qwen3", "qwen3"]);
    assert_eq!([Precision::F32Int8, Precision::Bf16Int8].map(float), ["qwen3", "qwen3-bf16"]);
    assert_eq!(float(Precision::Bf16Int4), "qwen3-bf16");
}
