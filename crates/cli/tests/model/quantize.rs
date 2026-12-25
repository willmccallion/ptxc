//! `ptxc quantize` on the MLP, calibrated on one batch of its input or
//! with its weights alone quantized.

use crate::{ptxc, write_model};

#[test]
fn quantize_reports_a_missing_calibration_set_before_using_the_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let model = write_model(dir.path());
    let missing = dir.path().join("missing");

    let output = ptxc(&[
        "quantize".as_ref(),
        model.as_os_str(),
        "--calibration".as_ref(),
        missing.as_os_str(),
        "-o".as_ref(),
        dir.path().join("out.onnx").as_os_str(),
    ]);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing"), "{stderr}");
}

#[test]
fn weights_only_quantizes_without_calibration_and_the_model_compiles() {
    let dir = tempfile::tempdir().unwrap();
    let model = crate::batched_with_external_weights(dir.path());
    let elsewhere = tempfile::tempdir().unwrap();
    let out = elsewhere.path().join("mlp-int8.onnx");

    let output = ptxc(&[
        "quantize".as_ref(),
        model.as_os_str(),
        "--weights-only".as_ref(),
        "int8".as_ref(),
        "-o".as_ref(),
        out.as_os_str(),
    ]);

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let reported = stderr.lines().find(|line| line.contains("Weights only"));
    assert!(reported.is_some_and(|line| line.trim_end().ends_with("int8")), "{stderr}");
    let compiled = ptxc(&[
        "compile".as_ref(),
        out.as_os_str(),
        "-o".as_ref(),
        elsewhere.path().join("mlp-int8.ptxc").as_os_str(),
        "--dim".as_ref(),
        "batch=2".as_ref(),
    ]);
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
}

/// What `ptxc quantize` with the options `mode` prints for a model of one
/// product.
fn complaint(mode: &[&str]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let model = write_model(dir.path());
    let out = dir.path().join("out.onnx");
    let mut args: Vec<&std::ffi::OsStr> =
        vec!["quantize".as_ref(), model.as_os_str(), "-o".as_ref(), out.as_os_str()];
    args.extend(mode.iter().map(std::ffi::OsStr::new));
    let output = ptxc(&args);
    assert!(!output.status.success() && !out.exists(), "{mode:?}");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn int8_weights_take_no_calibration_data() {
    for option in [["--calibration", "dir"], ["--method", "mse"], ["--dim", "batch=2"]] {
        let stderr = complaint(&[&["--weights-only", "int8"], &option[..]].concat());
        assert!(stderr.contains("cannot be used with"), "{option:?}: {stderr}");
    }
}

#[test]
fn all_but_int8_weights_need_calibration_data() {
    for mode in [&[][..], &["--weights-only", "int4"], &["--method", "smooth-quant"]] {
        assert!(complaint(mode).contains("--calibration <DIR>"), "{mode:?}");
    }
}

#[test]
fn int4_weights_take_no_method_of_picking_thresholds() {
    let stderr = complaint(&["--weights-only", "int4", "--calibration", "dir", "--method", "mse"]);

    assert!(stderr.contains("cannot be used with"), "{stderr}");
}

#[test]
fn a_missing_calibration_set_is_reported_before_using_the_gpu() {
    for mode in [["--weights-only", "int4"], ["--method", "smooth-quant"]] {
        let stderr = complaint(&[&mode[..], &["--calibration", "no-such-set"]].concat());

        assert!(stderr.contains("reading no-such-set"), "{mode:?}: {stderr}");
    }
}

#[cfg(feature = "gpu")]
mod gpu {
    use crate::ptxc;
    use prost::Message;
    use ptxc_core::{DType, Dim, HostTensor, Shape, TensorData};
    use ptxc_onnx::{tensor_from_proto, tensor_to_bytes};
    use ptxc_onnx_proto::ModelProto;
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// Held by each test while its `ptxc quantize` runs: BERT-base's 194
    /// activations at batch 32 fill most of the GPU, so two at once run out
    /// of memory.
    static GPU: Mutex<()> = Mutex::new(());

    fn gpu() -> MutexGuard<'static, ()> {
        GPU.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The calibration batch: `x` of shape `[2, 4]`, whose largest magnitude is 12.7.
    fn calibration_set(dir: &Path) -> std::path::PathBuf {
        let set = dir.join("calibration");
        std::fs::create_dir(&set).unwrap();
        let values = vec![1.0, -12.7, 0.5, 3.0, -2.0, 0.25, 4.0, -1.5];
        let shape = Shape::new(vec![Dim::new(2), Dim::new(4)]).unwrap();
        let x = HostTensor::new(shape, TensorData::F32(values)).unwrap();
        std::fs::write(set.join("input_0.pb"), tensor_to_bytes(&x, "x").unwrap()).unwrap();
        set
    }

    /// The f32 scale `name` of the QDQ model at `path`.
    fn scale(path: &Path, name: &str) -> f32 {
        let TensorData::F32(scale) = initializers(path).remove(name).unwrap().into_parts().1 else {
            panic!("{name} is not f32")
        };
        scale[0]
    }

    /// `h = x w1` of the MLP's calibration batch, by hand: `w1` holds
    /// `(n % 7) / 4 - 1/2` in row-major order.
    fn largest_h() -> f32 {
        let x = [[1.0_f32, -12.7, 0.5, 3.0], [-2.0, 0.25, 4.0, -1.5]];
        let w1 = |row: usize, column: usize| {
            f32::from(u8::try_from((row * 8 + column) % 7).unwrap()).mul_add(0.25, -0.5)
        };
        x.iter()
            .flat_map(|row| (0..8).map(move |j| (0..4).map(|k| row[k] * w1(k, j)).sum::<f32>()))
            .fold(0.0, |largest, h: f32| largest.max(h.abs()))
    }

    #[test]
    fn quantize_sizes_the_batch_and_reads_external_weights_beside_the_model() {
        let _gpu = gpu();
        let dir = tempfile::tempdir().unwrap();
        let model = crate::batched_with_external_weights(dir.path());
        let calibration = calibration_set(dir.path());
        let out = dir.path().join("mlp-int8.onnx");
        let elsewhere = tempfile::tempdir().unwrap();

        let output = std::process::Command::new(env!("CARGO_BIN_EXE_ptxc"))
            .args([
                "quantize".as_ref(),
                model.as_os_str(),
                "--calibration".as_ref(),
                calibration.as_os_str(),
                "-o".as_ref(),
                out.as_os_str(),
                "--dim".as_ref(),
                "batch=2".as_ref(),
                "--method".as_ref(),
                "min-max".as_ref(),
            ])
            .current_dir(elsewhere.path())
            .output()
            .unwrap();

        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(scale(&out, "x_scale"), 0.1);
        let expected = largest_h() / 127.0;
        let h = scale(&out, "h_scale");
        assert!((h - expected).abs() <= expected * 1e-5, "{h} against {expected}");
        let compiled = ptxc(&[
            "compile".as_ref(),
            out.as_os_str(),
            "-o".as_ref(),
            dir.path().join("mlp-int8.ptxc").as_os_str(),
            "--dim".as_ref(),
            "batch=2".as_ref(),
        ]);
        assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    }

    /// The initializers of the batched MLP quantized with `options` for its
    /// calibration batch.
    fn quantized_with(options: [&str; 2]) -> HashMap<String, HostTensor> {
        let _gpu = gpu();
        let dir = tempfile::tempdir().unwrap();
        let model = crate::batched_with_external_weights(dir.path());
        let calibration = calibration_set(dir.path());
        let out = dir.path().join("mlp-quantized.onnx");

        let output = ptxc(&[
            "quantize".as_ref(),
            model.as_os_str(),
            options[0].as_ref(),
            options[1].as_ref(),
            "--calibration".as_ref(),
            calibration.as_os_str(),
            "--dim".as_ref(),
            "batch=2".as_ref(),
            "-o".as_ref(),
            out.as_os_str(),
        ]);

        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        initializers(&out)
    }

    #[test]
    fn int4_weights_are_rounded_for_the_batches_they_multiply() {
        let quantized = quantized_with(["--weights-only", "int4"]);

        assert_eq!(quantized["w1_quantized"].dtype(), DType::I4);
    }

    #[test]
    fn smoothed_products_read_an_input_on_a_scale_for_each_of_its_columns() {
        let quantized = quantized_with(["--method", "smooth-quant"]);

        assert_eq!(quantized["x_scale"].shape().dims(), [Dim::new(4)]);
        assert_eq!(quantized["x_smoothed_scale"].shape().dims(), []);
        assert_eq!(quantized["w1_quantized"].dtype(), DType::I8);
        let TensorData::F32(scales) = quantized["x_scale"].data() else { panic!("not f32") };
        let peaks = [2.0, 12.7, 4.0, 3.0];
        let is_unclipped = |(scale, peak): (&f32, f32)| scale * 127.0 >= peak * 0.999_999;
        assert!(scales.iter().zip(peaks).all(is_unclipped), "{scales:?}");
    }

    #[test]
    fn percentile_clips_the_batch_below_its_largest_magnitude() {
        let _gpu = gpu();
        let dir = tempfile::tempdir().unwrap();
        let model = crate::write_model(dir.path());
        let calibration = calibration_set(dir.path());
        let out = dir.path().join("mlp-int8.onnx");

        let output = ptxc(&[
            "quantize".as_ref(),
            model.as_os_str(),
            "--calibration".as_ref(),
            calibration.as_os_str(),
            "-o".as_ref(),
            out.as_os_str(),
            "--method".as_ref(),
            "percentile".as_ref(),
        ]);

        // Eight values put 12.7 alone in the last of 2048 bins, whose lower
        // edge is the threshold.
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let expected = 12.7 * 2047.0 / 2048.0 / 127.0;
        let x = scale(&out, "x_scale");
        assert!((f64::from(x) - expected).abs() < 1e-7, "{x} against {expected}");
    }

    /// A calibration batch of 4096 rows of the batched MLP's `x`, 16384
    /// values spread as an exponential of mean 5: `-5 ln(1 - (k + 1/2) / n)`.
    fn exponential_set(dir: &Path) -> std::path::PathBuf {
        let set = dir.join("exponential");
        std::fs::create_dir(&set).unwrap();
        let count = 16_384_u32;
        let values = (0..count)
            .map(|k| {
                let quantile = (f64::from(k) + 0.5) / f64::from(count);
                ptxc_core::convert::f64_to_f32(-(1.0 - quantile).ln() * 5.0)
            })
            .collect();
        let shape = Shape::new(vec![Dim::new(4096), Dim::new(4)]).unwrap();
        let x = HostTensor::new(shape, TensorData::F32(values)).unwrap();
        std::fs::write(set.join("input_0.pb"), tensor_to_bytes(&x, "x").unwrap()).unwrap();
        set
    }

    /// The scale of the batched MLP's `x`, calibrated on `exponential_set`
    /// with `method` given to `ptxc quantize`, if any.
    fn exponential_scale(method: &[&str]) -> f32 {
        let _gpu = gpu();
        let dir = tempfile::tempdir().unwrap();
        let model = crate::batched_with_external_weights(dir.path());
        let calibration = exponential_set(dir.path());
        let out = dir.path().join("mlp-int8.onnx");
        let mut args: Vec<&std::ffi::OsStr> = vec![
            "quantize".as_ref(),
            model.as_os_str(),
            "--calibration".as_ref(),
            calibration.as_os_str(),
            "-o".as_ref(),
            out.as_os_str(),
            "--dim".as_ref(),
            "batch=4096".as_ref(),
        ];
        args.extend(method.iter().map(std::ffi::OsStr::new));

        let output = ptxc(&args);

        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        scale(&out, "x_scale")
    }

    #[test]
    fn entropy_clips_a_long_tail_as_modelopt_does() {
        // ModelOpt's `_compute_amax_entropy` on this histogram clips at bin
        // 1832 of 2048, 46.503136 of the range 51.98604.
        assert_eq!(exponential_scale(&["--method", "entropy"]), 0.366_166_4);
    }

    #[test]
    fn the_default_method_clips_a_long_tail_at_its_least_error() {
        // An exhaustive search in NumPy clips this histogram at bin 1885.
        assert_eq!(exponential_scale(&[]), 0.376_759_65);
        assert_eq!(exponential_scale(&["--method", "mse"]), 0.376_759_65);
    }

    /// Every initializer of `model`, by name.
    fn initializers(model: &Path) -> HashMap<String, HostTensor> {
        let proto = ModelProto::decode(std::fs::read(model).unwrap().as_slice()).unwrap();
        let graph = proto.graph.unwrap();
        graph
            .initializer
            .iter()
            .map(|tensor| (tensor.name.clone().unwrap(), tensor_from_proto(tensor, None).unwrap()))
            .collect()
    }

    /// Quantizes the f32 export `model` on its calibration set as D120's
    /// recipe does, and checks every grid and weight against ONNX
    /// Runtime's file: weights and biases exactly, scales within float
    /// rounding of a GPU's maxima against a CPU's.
    fn matches_onnx_runtime(model: &str, method: &str, calibration: &str, dims: &[&str]) {
        let _gpu = gpu();
        let root = ptxc_testkit::data::workspace_root().unwrap().join("data");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("int8.onnx");
        let source = root.join("models").join(model).join("model.onnx");
        let calibration = root.join("inputs").join(calibration);
        let mut args: Vec<&std::ffi::OsStr> = vec![
            "quantize".as_ref(),
            source.as_os_str(),
            "--calibration".as_ref(),
            calibration.as_os_str(),
            "-o".as_ref(),
            out.as_os_str(),
            "--method".as_ref(),
            method.as_ref(),
        ];
        for dim in dims {
            args.extend::<[&std::ffi::OsStr; 2]>(["--dim".as_ref(), dim.as_ref()]);
        }
        let output = ptxc(&args);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

        let ours = initializers(&out);
        let suffix = if method == "min-max" { String::new() } else { format!("-{method}") };
        let theirs = initializers(
            &root.join("models").join(format!("{model}-int8{suffix}")).join("model.onnx"),
        );
        assert_eq!(ours.len(), theirs.len());
        for (name, expected) in &theirs {
            let actual = &ours[name];
            match (actual.data(), expected.data()) {
                (TensorData::F32(actual), TensorData::F32(expected))
                    if name.ends_with("_scale") =>
                {
                    for (a, e) in actual.iter().zip(expected) {
                        assert!((a - e).abs() <= e * 1e-5, "{name}: {a} against {e}");
                    }
                }
                (actual, expected) => {
                    assert_eq!(actual.to_le_bytes(), expected.to_le_bytes(), "{name}");
                }
            }
        }
    }

    #[test]
    #[ignore = "needs the f32 and ONNX Runtime int8 ResNet-50 and its calibration set"]
    fn min_max_quantizes_resnet50_as_onnx_runtime_does() {
        matches_onnx_runtime("resnet50", "min-max", "imagenetv2-64-batch8", &["batch=8"]);
    }

    #[test]
    #[ignore = "needs the f32 and ONNX Runtime int8 BERT-base and its calibration set"]
    fn min_max_quantizes_bert_base_as_onnx_runtime_does() {
        matches_onnx_runtime(
            "bert-base",
            "min-max",
            "bert-base-batch32-sequence128-seed1",
            &["batch=32", "sequence=128"],
        );
    }

    #[test]
    #[ignore = "needs the f32 and ONNX Runtime percentile int8 ResNet-50 and its calibration set"]
    fn percentile_quantizes_resnet50_as_onnx_runtime_does() {
        matches_onnx_runtime("resnet50", "percentile", "imagenetv2-64-batch8", &["batch=8"]);
    }

    #[test]
    #[ignore = "needs the f32 and ONNX Runtime percentile int8 BERT-base and its calibration set"]
    fn percentile_quantizes_bert_base_as_onnx_runtime_does() {
        matches_onnx_runtime(
            "bert-base",
            "percentile",
            "bert-base-batch32-sequence128-seed1",
            &["batch=32", "sequence=128"],
        );
    }
}
