"""The command line: argument parsing and image selection."""

import pytest

from ptxc_baselines import cli, paths


def test_imagenet_takes_the_first_images_of_every_tenth_in_the_list():
    names = cli.select_images("imagenet", paths.IMAGENET_VAL, count=3, calibration=0)

    assert names == [
        "ILSVRC2012_val_00000010.JPEG",
        "ILSVRC2012_val_00000020.JPEG",
        "ILSVRC2012_val_00000030.JPEG",
    ]


def test_the_imagenet_list_holds_5000_distinct_images():
    names = paths.IMAGENET_LIST.read_text().split()

    assert len(set(names)) == 5000
    assert names[-1] == "ILSVRC2012_val_00050000.JPEG"


def test_random_sets_default_to_one_sequence_of_128():
    args = cli.parse(["random", "--model", "gpt2"])

    assert (args.batch, args.sequence, args.seed) == (1, 128, 0)


def test_an_unknown_image_source_is_rejected():
    with pytest.raises(SystemExit):
        cli.parse(["images", "--source", "cifar"])


def test_a_missing_image_directory_says_how_to_get_it(monkeypatch, tmp_path):
    missing = tmp_path / "absent"
    monkeypatch.setitem(cli.IMAGE_SOURCES, "imagenetv2", (missing, "imagenetv2", "fetch it"))

    with pytest.raises(SystemExit, match="absent does not exist: fetch it"):
        cli.run_images(cli.parse(["images", "--source", "imagenetv2"]))


def test_render_defaults_to_the_repositorys_readme():
    args = cli.parse(["render", "--results", "bench/results/run"])

    assert args.readme == str(paths.ROOT / "README.md")


def test_results_that_may_not_be_published_end_the_render_with_why(tmp_path):
    (tmp_path / "gemm-ptxc.json").write_text(
        '{"schema": 1, "framework": {"name": "ptxc", "version": "0.1.0", '
        '"commit": "abc", "dirty": true}, "environment": {}, "cases": []}'
    )
    readme = tmp_path / "README.md"
    readme.write_text("unchanged")

    with pytest.raises(SystemExit, match=r"gemm-ptxc\.json: run from uncommitted changes"):
        cli.run_render(cli.parse(["render", "--results", str(tmp_path), "--readme", str(readme)]))
    assert readme.read_text() == "unchanged"


def test_image_and_export_dtypes_default_to_f32():
    assert cli.parse(["images", "--source", "imagenetv2"]).dtype == "f32"
    assert cli.parse(["export", "--model", "resnet50"]).dtype == "f32"


def test_references_come_from_onnx_runtime_unless_pytorch_is_asked_for():
    default = cli.parse(["reference", "--model", "resnet50", "--inputs", "set"])
    torch_tool = cli.parse(
        ["reference", "--model", "resnet50-f16", "--inputs", "set", "--tool", "torch"]
    )

    assert (default.tool, torch_tool.tool) == ("ort", "torch")


def test_an_f16_image_set_is_named_and_stored_in_f16(monkeypatch, tmp_path):
    import numpy as np

    from ptxc_baselines import inputs

    source = tmp_path / "images"
    source.mkdir()
    monkeypatch.setitem(cli.IMAGE_SOURCES, "imagenetv2", (source, "imagenetv2", "fetch it"))
    monkeypatch.setattr(cli, "select_images", lambda *_: ["0/a.jpeg"])
    monkeypatch.setattr(
        inputs, "imagenet_inputs", lambda *_: np.full((1, 3, 2, 2), 0.1, dtype=np.float32)
    )
    monkeypatch.setattr(paths, "INPUTS", tmp_path / "inputs")

    out = cli.run_images(cli.parse(["images", "--source", "imagenetv2", "--dtype", "f16"]))

    assert out == tmp_path / "inputs" / "imagenetv2-16-f16"
    (images,) = inputs.read_set(out)
    assert images.dtype == np.float16
    np.testing.assert_array_equal(images, np.float16(0.1))


def fake_images(monkeypatch, tmp_path, names):
    """ImageNetV2 as `names`, each image preprocessed to a constant."""
    import numpy as np

    from ptxc_baselines import inputs

    source = tmp_path / "images"
    source.mkdir()
    monkeypatch.setitem(cli.IMAGE_SOURCES, "imagenetv2", (source, "imagenetv2", "fetch it"))
    monkeypatch.setattr(cli, "select_images", lambda *_: names)
    monkeypatch.setattr(
        inputs,
        "imagenet_inputs",
        lambda _, chosen: np.full((len(chosen), 3, 2, 2), 0.5, dtype=np.float32),
    )
    monkeypatch.setattr(paths, "INPUTS", tmp_path / "inputs")


def test_an_image_set_in_parts_writes_each_part_with_its_images_and_classes(monkeypatch, tmp_path):
    from onnx import load_tensor, numpy_helper

    from ptxc_baselines import inputs

    fake_images(monkeypatch, tmp_path, ["3/a.jpeg", "3/b.jpeg", "7/c.jpeg", "9/d.jpeg"])
    args = cli.parse(["images", "--source", "imagenetv2", "--count", "4", "--batch", "2"])

    out = cli.run_images(args)

    assert out == tmp_path / "inputs" / "imagenetv2-4-batch2"
    assert inputs.parts(out) == [out / "part-000", out / "part-001"]
    labels = [
        numpy_helper.to_array(load_tensor(str(part / "label_0.pb"))) for part in inputs.parts(out)
    ]
    assert [list(part) for part in labels] == [[3, 3], [7, 9]]
    assert all(inputs.read_set(part)[0].shape == (2, 3, 2, 2) for part in inputs.parts(out))


def test_a_batch_that_does_not_divide_the_count_is_rejected(monkeypatch, tmp_path):
    fake_images(monkeypatch, tmp_path, ["0/a.jpeg", "0/b.jpeg", "0/c.jpeg"])
    args = cli.parse(["images", "--source", "imagenetv2", "--count", "3", "--batch", "2"])

    with pytest.raises(SystemExit, match="does not divide --count 3 into whole parts"):
        cli.run_images(args)


def test_imagenet_classes_come_from_the_extracted_labels(tmp_path):
    (tmp_path / "labels.json").write_text('{"a.JPEG": 4, "b.JPEG": 0}')

    assert cli.image_classes("imagenet", tmp_path, ["b.JPEG", "a.JPEG"]) == [0, 4]


def test_references_are_cached_for_each_part_of_a_set(monkeypatch, tmp_path):
    for part in ["part-001", "part-000"]:
        (tmp_path / "set" / part).mkdir(parents=True)
    cached = []
    monkeypatch.setitem(cli.TORCH_REFERENCES, "torch", lambda _, part: cached.append(part) or part)
    args = cli.parse(["reference", "--model", "resnet50-f16", "--inputs", str(tmp_path / "set")])
    args.tool = "torch"

    last = cli.run_reference(args)

    assert cached == [tmp_path / "set" / "part-000", tmp_path / "set" / "part-001"]
    assert last == tmp_path / "set" / "part-001"


def test_only_imagenetv2_has_calibration_sets():
    with pytest.raises(ValueError, match="ImageNetV2"):
        cli.select_images("imagenet", paths.IMAGENET_VAL, count=3, calibration=1)
