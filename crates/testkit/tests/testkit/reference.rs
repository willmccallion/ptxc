//! Input sets and cached ONNX Runtime and PyTorch references.

use ptxc_core::{Dim, HostTensor};
use ptxc_onnx::tensor_to_bytes;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::data::{DataError, Export, Precision, workspace_root};
use ptxc_testkit::reference::{
    Conversations, ImageParts, ImageSource, InputSet, LanguageModel, ReferenceError, SENTENCE,
    Seed, SentenceParts, TextWindows, Tool, WINDOW, cache_directory, input_set_id, inputs,
    reference, reference_under,
};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// The id `ptxc-baselines`' tests also check for this fixture.
const FIXTURE_ID: &str = "1b45c6b27a40be0bd568351f3ad0c40074fa259d4d14b810edc0abfd59e87379";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/input-set")
}

#[test]
fn the_shared_fixture_has_the_id_python_computes() {
    assert_eq!(input_set_id(&fixture()).unwrap(), FIXTURE_ID);
}

#[test]
fn a_directory_without_inputs_has_no_id() {
    let empty = tempfile::tempdir().unwrap();

    assert!(matches!(input_set_id(empty.path()), Err(ReferenceError::Io { .. })));
}

#[test]
fn input_sets_read_in_input_order() {
    let tensors = inputs(&fixture()).unwrap();

    assert_eq!(tensors.len(), 2);
    assert_eq!(tensors[0].dtype(), ptxc_core::DType::F32);
    assert_eq!(tensors[1].dtype(), ptxc_core::DType::I64);
}

#[test]
fn input_sets_are_named_and_made_as_the_baselines_cli_does() {
    let images = InputSet::Images {
        source: ImageSource::ImageNetV2,
        count: Dim::new(16),
        precision: Precision::F32,
    };
    let validation = InputSet::Images {
        source: ImageSource::ImageNet,
        count: Dim::new(8),
        precision: Precision::F16,
    };
    let random = InputSet::Random {
        model: "gpt2",
        batch: Dim::new(2),
        sequence: Dim::new(64),
        seed: Seed::new(7),
    };
    let command =
        |arguments: &str| format!("uv run --project baselines ptxc-baselines {arguments}");

    assert_eq!(images.name(), "imagenetv2-16");
    assert_eq!(images.command(), command("images --source imagenetv2 --count 16"));
    assert_eq!(validation.name(), "imagenet-val-8-f16");
    assert_eq!(validation.command(), command("images --source imagenet --count 8 --dtype f16"));
    assert_eq!(random.name(), "gpt2-batch2-sequence64-seed7");
    assert_eq!(random.command(), command("random --model gpt2 --batch 2 --sequence 64 --seed 7"));
}

/// SHA-256 of `model bytes`, the stand-in model file's contents.
const MODEL_SHA256: &str = "9cb7487000bc86ac36ce83c4acfabe8878552be99572a6770f65ab1d048a5c48";

/// A model file and the directory its references for the fixture live in.
fn cached_model(root: &Path) -> (PathBuf, PathBuf) {
    let model = root.join("model.onnx");
    std::fs::write(&model, b"model bytes").unwrap();
    (model, root.join("reference").join(MODEL_SHA256).join(FIXTURE_ID))
}

#[test]
fn the_reference_is_read_from_its_tool_directory() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    let tool = directory.join("ort-1.32.0");
    std::fs::create_dir_all(&tool).unwrap();
    let _bytes: u64 =
        std::fs::copy(fixture().join("input_1.pb"), tool.join("output_0.pb")).unwrap();

    let outputs =
        reference_under(&temp.path().join("reference"), Tool::OnnxRuntime, &model, &fixture())
            .unwrap();

    let [output] = outputs.as_slice() else { panic!("{} outputs", outputs.len()) };
    assert_eq!(compare(output, &inputs(&fixture()).unwrap()[1], Tolerance::Exact), Ok(()));
}

#[test]
fn a_missing_reference_names_the_command_that_caches_it() {
    let temp = tempfile::tempdir().unwrap();
    let (model, _) = cached_model(temp.path());

    let error =
        reference_under(&temp.path().join("reference"), Tool::OnnxRuntime, &model, &fixture());

    let Err(ReferenceError::Missing(DataError::NotFetched { fetch, .. })) = error else {
        panic!("{error:?}")
    };
    assert!(fetch.starts_with("uv run --project baselines ptxc-baselines reference --model "));
    assert!(fetch.contains(&format!("--inputs {}", fixture().display())), "{fetch}");
}

#[test]
fn several_cached_versions_are_ambiguous() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    for version in ["ort-1.31.0", "ort-1.32.0"] {
        std::fs::create_dir_all(directory.join(version)).unwrap();
    }

    let error =
        reference_under(&temp.path().join("reference"), Tool::OnnxRuntime, &model, &fixture());

    let Err(ReferenceError::Ambiguous { mut found, .. }) = error else { panic!("{error:?}") };
    found.sort();
    assert_eq!(found, ["ort-1.31.0", "ort-1.32.0"]);
}

#[test]
fn a_missing_input_set_names_the_command_that_makes_it() {
    let unmade = InputSet::Random {
        model: "mlp",
        batch: Dim::new(3),
        sequence: Dim::new(5),
        seed: Seed::new(987_654_321),
    };

    let Err(DataError::NotFetched { path, fetch }) = unmade.directory() else { panic!() };

    assert!(path.ends_with("data/inputs/mlp-batch3-sequence5-seed987654321"), "{}", path.display());
    assert_eq!(fetch, unmade.command());
}

#[test]
fn a_reference_directory_without_an_ort_version_is_missing() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    std::fs::create_dir_all(directory.join("torch-2.14.1")).unwrap();

    let error =
        reference_under(&temp.path().join("reference"), Tool::OnnxRuntime, &model, &fixture());

    assert!(
        matches!(error, Err(ReferenceError::Missing(DataError::NotFetched { .. }))),
        "{error:?}"
    );
}

#[test]
fn the_workspace_reference_is_looked_up_under_data_reference() {
    let temp = tempfile::tempdir().unwrap();
    let (model, _) = cached_model(temp.path());

    let error = reference(Tool::OnnxRuntime, &model, &fixture());

    let Err(ReferenceError::Missing(DataError::NotFetched { path, .. })) = error else {
        panic!("{error:?}")
    };
    let expected = workspace_root().unwrap().join("data/reference").join(MODEL_SHA256);
    assert!(path.starts_with(&expected), "{}", path.display());
}

const RESNET50_F16: Export = Export { model: "resnet50", precision: Precision::F16 };

/// `tool`'s directory `version`, cached for `model` on the fixture under
/// `directory`, holding the fixture's second input as its one output.
fn cache_output(directory: &Path, version: &str) {
    let tool = directory.join(version);
    std::fs::create_dir_all(&tool).unwrap();
    let _bytes: u64 =
        std::fs::copy(fixture().join("input_1.pb"), tool.join("output_0.pb")).unwrap();
}

#[test]
fn each_tool_reads_only_its_own_cached_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    let root = temp.path().join("reference");
    cache_output(&directory, "torch-2.14.1+cu130");

    let pytorch = reference_under(&root, Tool::PyTorch(RESNET50_F16), &model, &fixture());
    let onnx_runtime = reference_under(&root, Tool::OnnxRuntime, &model, &fixture());

    assert_eq!(pytorch.unwrap().len(), 1);
    assert!(matches!(onnx_runtime, Err(ReferenceError::Missing(_))), "{onnx_runtime:?}");
}

#[test]
fn a_missing_pytorch_reference_names_the_export_it_runs() {
    let temp = tempfile::tempdir().unwrap();
    let (model, _) = cached_model(temp.path());

    let error = reference_under(
        &temp.path().join("reference"),
        Tool::PyTorch(RESNET50_F16),
        &model,
        &fixture(),
    );

    let Err(ReferenceError::Missing(DataError::NotFetched { path, fetch })) = error else {
        panic!("{error:?}")
    };
    assert!(path.ends_with("torch-<version>"), "{}", path.display());
    let expected = format!(
        "uv run --project baselines ptxc-baselines reference --tool torch --model resnet50-f16 \
         --inputs {}",
        fixture().display()
    );
    assert_eq!(fetch, expected);
}

#[test]
fn an_input_set_binds_the_symbolic_dims_its_models_take() {
    let images = InputSet::Images {
        source: ImageSource::ImageNetV2,
        count: Dim::new(16),
        precision: Precision::F16,
    };
    let random = InputSet::Random {
        model: "bert-base",
        batch: Dim::new(2),
        sequence: Dim::new(64),
        seed: Seed::new(0),
    };

    let image_dims = images.import_options().symbolic_dims;
    let random_dims = random.import_options().symbolic_dims;

    assert_eq!(image_dims.len(), 1);
    assert_eq!(image_dims["batch"], Dim::new(16));
    assert_eq!((random_dims["batch"], random_dims["sequence"]), (Dim::new(2), Dim::new(64)));
}

/// ImageNet's 5,000 listed images in f16, in parts of 100.
const IMAGENET_PARTS: ImageParts = ImageParts {
    source: ImageSource::ImageNet,
    count: Dim::new(5000),
    batch: NonZeroU64::new(100).unwrap(),
    precision: Precision::F16,
};

#[test]
fn image_sets_in_parts_are_named_and_made_as_the_baselines_cli_does() {
    let v2 = ImageParts {
        source: ImageSource::ImageNetV2,
        count: Dim::new(16),
        batch: NonZeroU64::new(8).unwrap(),
        precision: Precision::F32,
    };
    let command =
        |arguments: &str| format!("uv run --project baselines ptxc-baselines {arguments}");

    assert_eq!(IMAGENET_PARTS.name(), "imagenet-val-5000-batch100-f16");
    assert_eq!(
        IMAGENET_PARTS.command(),
        command("images --source imagenet --count 5000 --batch 100 --dtype f16")
    );
    assert_eq!(v2.name(), "imagenetv2-16-batch8");
    assert_eq!(v2.command(), command("images --source imagenetv2 --count 16 --batch 8"));
}

#[test]
fn a_missing_part_names_the_command_that_makes_the_set() {
    let unmade = ImageParts { count: Dim::new(987_654_300), ..IMAGENET_PARTS };

    let Err(DataError::NotFetched { path, fetch }) = unmade.parts() else { panic!() };

    assert!(path.ends_with("imagenet-val-987654300-batch100-f16/part-000"), "{}", path.display());
    assert_eq!(fetch, unmade.command());
}

#[test]
fn a_part_s_labels_are_read_from_its_label_file() {
    let part = tempfile::tempdir().unwrap();
    let labels = HostTensor::vector(vec![3_i64, 999, 0].into());
    std::fs::write(part.path().join("label_0.pb"), tensor_to_bytes(&labels, "labels").unwrap())
        .unwrap();

    let read = IMAGENET_PARTS.labels(part.path()).unwrap();

    assert_eq!(compare(&read, &labels, Tolerance::Exact), Ok(()));
}

#[test]
fn a_part_without_labels_names_the_command_that_makes_the_set() {
    let part = tempfile::tempdir().unwrap();

    let error = IMAGENET_PARTS.labels(part.path());

    let Err(ReferenceError::Missing(DataError::NotFetched { path, fetch })) = error else {
        panic!("{error:?}")
    };
    assert_eq!(path, part.path().join("label_0.pb"));
    assert_eq!(fetch, IMAGENET_PARTS.command());
}

#[test]
fn a_set_in_parts_imports_with_a_part_s_batch() {
    let options = IMAGENET_PARTS.import_options();

    assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(100)));
    assert_eq!(options.symbolic_dims.len(), 1);
}

#[test]
fn log_probabilities_are_read_apart_from_pytorch_s_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    let root = temp.path().join("reference");
    cache_output(&directory, "torch-2.14.1+cu130");
    let gpt2 = Export { model: "gpt2", precision: Precision::F32 };

    let missing = reference_under(&root, Tool::PyTorchLogProbs(gpt2), &model, &fixture());
    cache_output(&directory, "log-probs-torch-2.14.1+cu130");
    let log_probs = reference_under(&root, Tool::PyTorchLogProbs(gpt2), &model, &fixture());
    let outputs = reference_under(&root, Tool::PyTorch(gpt2), &model, &fixture());

    let Err(ReferenceError::Missing(DataError::NotFetched { fetch, .. })) = missing else {
        panic!("{missing:?}")
    };
    assert!(fetch.contains("reference --tool torch-log-probs --model gpt2 "), "{fetch}");
    assert_eq!(log_probs.unwrap().len(), 1);
    assert_eq!(outputs.unwrap().len(), 1);
}

#[test]
fn a_greedy_reply_is_read_apart_from_pytorch_s_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let (model, directory) = cached_model(temp.path());
    let root = temp.path().join("reference");
    cache_output(&directory, "torch-2.14.1+cu130");
    let greedy = Tool::PyTorchGreedy(Export { model: "qwen3", precision: Precision::Bf16 });

    let missing = reference_under(&root, greedy, &model, &fixture());
    cache_output(&directory, "greedy-torch-2.14.1+cu130");
    let reply = reference_under(&root, greedy, &model, &fixture());

    let Err(ReferenceError::Missing(DataError::NotFetched { fetch, .. })) = missing else {
        panic!("{missing:?}")
    };
    assert!(fetch.contains("reference --tool torch-greedy --model qwen3-bf16 "), "{fetch}");
    assert_eq!(reply.unwrap().len(), 1);
}

#[test]
fn conversations_not_made_name_the_command_that_makes_them() {
    let unmade = Conversations { model: LanguageModel::Gpt2 };

    let Err(DataError::NotFetched { path, fetch }) = unmade.parts() else { panic!() };

    assert!(path.ends_with("data/inputs/conversations-gpt2/part-000"), "{}", path.display());
    assert_eq!(fetch, "uv run --project baselines ptxc-baselines conversations --model gpt2");
}

/// WikiText-2's windows of `model`'s tokens in parts of `batch`.
const fn text_windows(model: LanguageModel, batch: u64) -> TextWindows {
    TextWindows { model, batch: NonZeroU64::new(batch).unwrap() }
}

#[test]
fn text_windows_are_named_made_and_imported_as_the_baselines_cli_writes_them() {
    let [gpt2, qwen3] =
        [LanguageModel::Gpt2, LanguageModel::Qwen3].map(|model| text_windows(model, 4));
    let options = qwen3.import_options();

    assert_eq!(gpt2.name(), "wikitext-2-test-window1024-batch4");
    assert_eq!(qwen3.name(), "wikitext-2-test-qwen3-window1024-batch4");
    assert_eq!(
        [gpt2, qwen3].map(|windows| windows.command()),
        ["gpt2", "qwen3"].map(|model| format!(
            "uv run --project baselines ptxc-baselines wikitext --model {model} --batch 4"
        ))
    );
    assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(4)));
    assert_eq!(options.symbolic_dims.get("sequence"), Some(&WINDOW));
}

#[test]
fn a_missing_window_part_names_the_command_that_makes_the_set() {
    let unmade = text_windows(LanguageModel::Gpt2, 7);

    let Err(DataError::NotFetched { path, fetch }) = unmade.parts() else { panic!() };

    assert!(path.ends_with("wikitext-2-test-window1024-batch7/part-000"), "{}", path.display());
    assert_eq!(fetch, unmade.command());
}

/// SST-2's validation sentences in parts of 8.
const SST2_PARTS: SentenceParts = SentenceParts { batch: NonZeroU64::new(8).unwrap() };

#[test]
fn sentence_sets_are_named_made_and_imported_as_the_baselines_cli_writes_them() {
    let options = SST2_PARTS.import_options();

    assert_eq!(SST2_PARTS.name(), "sst2-validation-872-batch8");
    assert_eq!(
        SST2_PARTS.command(),
        "uv run --project baselines ptxc-baselines sst2 --split validation --batch 8"
    );
    assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(8)));
    assert_eq!(options.symbolic_dims.get("sequence"), Some(&SENTENCE));
}

#[test]
fn a_missing_sentence_part_names_the_command_that_makes_the_set() {
    // 109 parts of 8 make 872; a set of parts of 109 is never made.
    let unmade = SentenceParts { batch: NonZeroU64::new(109).unwrap() };

    let Err(DataError::NotFetched { path, fetch }) = unmade.parts() else { panic!() };

    assert!(path.ends_with("sst2-validation-872-batch109/part-000"), "{}", path.display());
    assert_eq!(fetch, unmade.command());
}

#[test]
fn a_sentence_part_s_labels_are_read_from_its_label_file() {
    let part = tempfile::tempdir().unwrap();
    let labels = HostTensor::vector(vec![1_i64, 0, 0, 1].into());
    std::fs::write(part.path().join("label_0.pb"), tensor_to_bytes(&labels, "labels").unwrap())
        .unwrap();

    let read = SST2_PARTS.labels(part.path()).unwrap();

    assert_eq!(compare(&read, &labels, Tolerance::Exact), Ok(()));
}

#[test]
fn a_model_s_key_covers_the_weights_stored_beside_it() {
    let root = tempfile::tempdir().unwrap();
    let inputs = root.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    std::fs::write(inputs.join("input_0.pb"), b"input").unwrap();
    let key = |name: &str, model: &[u8], weights: Option<&[u8]>| {
        let path = root.path().join(name);
        std::fs::write(&path, model).unwrap();
        if let Some(weights) = weights {
            std::fs::write(root.path().join(format!("{name}.data")), weights).unwrap();
        }
        cache_directory(Path::new(""), &path, &inputs).unwrap()
    };

    let apart = key("apart.onnx", b"graph", Some(b"weights"));

    assert_eq!(apart, key("whole.onnx", b"graphweights", None));
    assert_ne!(apart, key("other.onnx", b"graph", Some(b"others!")));
}
