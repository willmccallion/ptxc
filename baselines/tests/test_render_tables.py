"""The README's result tables, rendered from one run's results."""

import json

import pytest

from ptxc_baselines import (
    build_tables,
    conv_tables,
    gemm_tables,
    generation_tables,
    models_tables,
    render_tables,
    tables,
    tuning_tables,
)

GPU = {"gpu": "NVIDIA GeForce RTX 4060 Ti", "driver": "595.112.07"}


def clocks(*, held=True, events=()):
    before = {"sm_mhz": 2700, "mem_mhz": 8751, "temperature_c": 50, "events": []}
    after = {"sm_mhz": 2700 if held else 2610, "mem_mhz": 8751, "temperature_c": 60}
    return {"before": before, "after": {**after, "events": list(events)}, "held": held}


def case(case_id, params, median_us, **state):
    return {
        "id": case_id,
        "params": params,
        "verified": state.get("verified", True),
        "clocks": clocks(held=state.get("held", True), events=state.get("events", ())),
        "median_us": median_us,
        "p10_us": median_us * 0.99,
        "p90_us": median_us * 1.01,
    }


def document(suite, name, cases, *, dirty=False):
    framework = {"name": name, "version": "1.0", "commit": "abc123def456", "dirty": dirty}
    return {"schema": 1, "suite": suite, "framework": framework, "environment": GPU, "cases": cases}


def gemm(m, n, k, dtype="f16", layout="NN"):
    params = {"m": m, "n": n, "k": k, "dtype": dtype, "layout": layout}
    return f"gemm/{dtype}/{layout}/{m}x{n}x{k}", params


def conv(layer, batch):
    params = {
        "layer": layer,
        "batch": batch,
        "channels": 64,
        "features": 64,
        "size": 56,
        "kernel": 3,
        "stride": 1,
        "pad": 1,
        "dtype": "f16",
    }
    return f"conv/f16/{layer}/b{batch}", params


def write(directory, documents):
    for doc in documents:
        name = f"{doc['suite']}-{doc['framework']['name']}.json"
        (directory / name).write_text(json.dumps(doc))


def test_results_from_uncommitted_code_unverified_or_with_moving_clocks_are_refused():
    cases = [
        case(*gemm(256, 256, 256), 10.0, verified=False),
        case(*gemm(512, 512, 512), 20.0, held=False),
    ]

    found = tables.problems(document("gemm", "ptxc", cases, dirty=True), "gemm-ptxc.json")

    assert found == [
        "gemm-ptxc.json: run from uncommitted changes",
        "gemm-ptxc.json: gemm/f16/NN/256x256x256 was not verified",
        "gemm-ptxc.json: gemm/f16/NN/512x512x512's clocks moved during its series",
    ]


def test_a_baselines_series_slowed_by_the_power_cap_is_published_marked():
    sagged = case(*gemm(256, 256, 256), 8.0, held=False, events=["sw_power_cap"])
    theirs = document("gemm", "cublas", [sagged])

    timing = tables.results(theirs).timings["gemm/f16/NN/256x256x256"]

    assert tables.problems(theirs, "gemm-cublas.json") == []
    assert tables.microseconds(timing) == "8.0\u2021"
    assert (
        "\u2021 The GPU's power cap pulled the SM clock below the lock during this "
        "baseline's series, which can only slow it; the lowest clock read at the end "
        "of one was 2610 MHz" in tables.capped_note({"cublas": tables.results(theirs)})
    )


def test_a_series_the_gpu_only_called_idle_is_not_marked_capped():
    idle = case(*gemm(256, 256, 256), 8.0, events=["gpu_idle"])

    timing = tables.results(document("gemm", "cublas", [idle])).timings[idle["id"]]

    assert tables.microseconds(timing) == "8.0"


def test_ptxcs_series_must_hold_its_clocks_even_under_the_power_cap():
    sagged = case(*gemm(256, 256, 256), 8.0, held=False, events=["sw_power_cap"])

    found = tables.problems(document("gemm", "ptxc", [sagged]), "gemm-ptxc.json")

    assert found == ["gemm-ptxc.json: gemm/f16/NN/256x256x256's clocks moved during its series"]


def test_loading_refuses_every_file_that_may_not_be_published(tmp_path):
    ours = document("gemm", "ptxc", [case(*gemm(256, 256, 256), 10.0)], dirty=True)
    theirs = document("gemm", "cublas", [case(*gemm(256, 256, 256), 8.0, held=False)])
    write(tmp_path, [ours, theirs])

    with pytest.raises(tables.RenderError) as refused:
        tables.load(tmp_path, "gemm")

    assert "gemm-ptxc.json: run from uncommitted changes" in str(refused.value)
    assert "gemm-cublas.json: gemm/f16/NN/256x256x256's clocks" in str(refused.value)


def loaded_gemm(timings):
    """Each framework's results from `(problem, ptxc, cuBLAS, best of 8)`
    times; `None` where cuBLAS does not run the problem."""
    columns = {"ptxc": [], "cublas": [], "cublas-best-of-8": []}
    for problem, *times in timings:
        for name, time in zip(columns, times, strict=True):
            if time is not None:
                columns[name].append(case(*problem, time))
    return {name: tables.results(document("gemm", name, cases)) for name, cases in columns.items()}


def test_the_gemm_summary_gives_each_type_and_layout_its_geometric_mean_and_extremes():
    rows = gemm_tables.rows(
        loaded_gemm(
            [
                (gemm(1024, 1024, 1024), 10.0, 8.0, 5.0),
                (gemm(2048, 2048, 2048), 40.0, 50.0, 40.0),
                (gemm(256, 256, 256, "e4m3"), 2.0, None, None),
            ]
        )
    )

    text = gemm_tables.summary(rows)

    # 0.8 and 1.25 have a geometric mean of 1; against the best, 0.5 and 1.
    assert "| f16 | NN | 2 | 100% | 71% | 1 of 2 | 1024x1024x1024 (80%) |" in text
    none = tables.NONE
    assert f"| e4m3 | NN | 1 | {none} | {none} | 0 of 0 | {none} |" in text


def test_the_exit_metric_takes_f16_problems_of_at_least_1024_by_layout():
    rows = gemm_tables.rows(
        loaded_gemm(
            [
                (gemm(1024, 1024, 1024), 10.0, 9.0, 9.0),
                (gemm(1024, 1024, 1024, layout="NT"), 10.0, 6.0, 6.0),
                (gemm(1024, 768, 1024), 10.0, 1.0, 1.0),
                (gemm(1024, 1024, 1024, "bf16"), 10.0, 1.0, 1.0),
            ]
        )
    )

    metric = gemm_tables.exit_metric(rows)

    # NN at 90% and NT at 60%: their geometric mean is 73%.
    assert metric.endswith("throughput: 73% (NN 90%, NT 60%).")


def test_a_gemm_rate_counts_two_operations_per_multiply_add():
    row = gemm_tables.rows(loaded_gemm([(gemm(1000, 1000, 1000), 2000.0, None, None)]))[0]

    assert row.rate() == pytest.approx(1.0)


#: The conv sweep's frameworks, in the order `loaded_conv` takes their times.
CONV_FRAMEWORKS = ["ptxc", "ptxc-channels-last", "pytorch", "pytorch-channels-last"]


def loaded_conv(timings, frameworks=CONV_FRAMEWORKS):
    """Each of `frameworks`' results for `timings`, each a problem and each
    framework's time, in order."""
    columns = {name: [] for name in frameworks}
    for problem, *times in timings:
        for name, time in zip(columns, times, strict=True):
            columns[name].append(case(*problem, time))
    return {name: tables.results(document("conv", name, cases)) for name, cases in columns.items()}


def test_the_conv_summary_compares_each_ptxc_layout_with_cudnns_and_with_each_other():
    rows = conv_tables.rows(
        loaded_conv(
            [
                (conv("layer1", 1), 10.0, 5.0, 5.0, 4.0),
                (conv("layer2", 1), 10.0, 8.0, 20.0, 5.0),
                (conv("layer1", 8), 30.0, 20.0, 15.0, 15.0),
            ]
        )
    )

    text = conv_tables.summary(rows)

    assert "| 1 | 2 | 100% | 71% | 1.58x | 1 of 2 | layer1 (50%) |" in text
    assert "| 8 | 1 | 50% | 75% | 1.50x | 0 of 1 | layer1 (50%) |" in text


def test_a_conv_run_without_ptxcs_channels_last_layers_leaves_their_columns_empty():
    frameworks = ["ptxc", "pytorch", "pytorch-channels-last"]
    loaded = loaded_conv([(conv("layer1", 1), 10.0, 5.0, 4.0)], frameworks)

    text = conv_tables.summary(conv_tables.rows(loaded))

    assert "| 1 | 1 | 50% | \u2013 | \u2013 | 0 of 1 | layer1 (50%) |" in text


def test_a_conv_rate_counts_the_direct_convolutions_multiply_adds():
    row = conv_tables.rows(loaded_conv([(conv("layer1", 1), 1.0, 1.0, 1.0, 1.0)]))[0]

    # 64 output channels of 56 by 56, each summing 64 channels of 3 by 3.
    operations = 2 * 64 * 56 * 56 * 64 * 9
    assert row.rate() == pytest.approx(operations / 1e6)


def test_only_the_text_between_a_suites_markers_is_replaced():
    text = "a\n<!-- bench:gemm:begin -->\nold\n<!-- bench:gemm:end -->\nb"

    replaced = tables.replace_between(text, "gemm", "new")

    assert replaced == "a\n<!-- bench:gemm:begin -->\nnew\n<!-- bench:gemm:end -->\nb"
    with pytest.raises(tables.RenderError):
        tables.replace_between(text, "conv", "new")


def test_a_run_renders_the_readme_and_every_case_beside_its_results(tmp_path):
    run = tmp_path / "bench" / "results" / "2026-11-25-abc123"
    run.mkdir(parents=True)
    write(
        run,
        [
            document(
                "gemm", "ptxc", [case(*gemm(1024, 1024, 1024), 10.0, events=["sw_power_cap"])]
            ),
            document("gemm", "cublas", [case(*gemm(1024, 1024, 1024), 9.0)]),
        ],
    )
    readme = tmp_path / "README.md"
    markers = "<!-- bench:{0}:begin -->\n<!-- bench:{0}:end -->"
    readme.write_text(markers.format("gemm") + "\n" + markers.format("conv") + "\n")

    rendered = render_tables.render(run, readme)

    text = readme.read_text()
    assert rendered == ["gemm"]
    assert "| f16 | NN | 1 | 90% |" in text
    assert (
        "[bench/results/2026-11-25-abc123/gemm.md](bench/results/2026-11-25-abc123/gemm.md)" in text
    )
    assert "<!-- bench:conv:begin -->\n<!-- bench:conv:end -->" in text
    page = (run / "gemm.md").read_text()
    assert "NVIDIA GeForce RTX 4060 Ti, driver 595.112.07, SM at 2700 MHz." in page
    none = tables.NONE
    assert f"| 1024x1024x1024 | 10.0† | 214.75 | 9.0 | 90% | {none} | {none} |" in page
    assert "† The GPU reported a power or thermal cap" in page


def test_results_in_another_schema_are_refused():
    later = {**document("gemm", "ptxc", []), "schema": 2}

    assert tables.problems(later, "gemm-ptxc.json") == ["gemm-ptxc.json: schema 2, not 1"]


def model_case(name, dtype, batch, **extra):
    params = {"model": name, "dtype": dtype, "batch": batch, **extra}
    return f"models/{name}/{dtype}/b{batch}", params


def loaded_models(timings):
    """ptxc's and each baseline's results for `timings`, each a case and its
    ptxc median then each baseline's in `models_tables.BASELINES`' order,
    `None` for a baseline that did not run it; ptxc's copies are 100 and
    50 µs."""
    names = list(models_tables.BASELINES)
    files = {"ptxc": [], **{name: [] for name in names}}
    for (case_id, params), (ours, *theirs) in timings:
        files["ptxc"] += [
            case(case_id, params, ours),
            case(case_id + "/upload", params, 100.0),
            case(case_id + "/download", params, 50.0),
        ]
        for name, median in zip(names, theirs, strict=True):
            if median is not None:
                files[name].append(case(case_id, params, median))
    docs = [document("models", name, cases) for name, cases in files.items()]
    return {doc["framework"]["name"]: tables.results(doc) for doc in docs}


def test_the_models_summary_times_each_case_on_every_framework_against_the_fastest():
    loaded = loaded_models(
        [
            (model_case("resnet50", "f16", 8), (2000.0, 4000.0, 2500.0, 3000.0, 1000.0)),
            (model_case("bert-base", "f16", 1, sequence=128), (1500.0, 3000.0, None, None, None)),
        ]
    )

    found = models_tables.rows(loaded)
    summary = models_tables.summary(found)

    assert len(found) == 2
    assert (
        "| resnet50 | f16 | 8 | 2.00 | 4.00 | 2.50 | 3.00 | 1.00 | 0.50x | 4,000 | 0.15 |"
        in summary
    )
    assert (
        "| bert-base, 128 tokens | f16 | 1 | 1.50 | 3.00 | \u2013 | \u2013 | \u2013 | 2.00x |"
        in summary
    )


def test_a_quantized_case_is_compared_with_tensorrt_alone():
    loaded = loaded_models([(model_case("resnet50", "int8", 8), (900.0, None, None, None, 300.0))])

    summary = models_tables.summary(models_tables.rows(loaded))

    assert "| resnet50 | int8 | 8 | 0.90 | \u2013 | \u2013 | \u2013 | 0.30 | 0.33x |" in summary


def test_the_full_models_table_gives_every_framework_s_spread_and_ptxcs_copies():
    loaded = loaded_models(
        [(model_case("resnet50", "f32", 1), (1000.0, 2000.0, 3000.0, 4000.0, 5000.0))]
    )

    full = models_tables.full(models_tables.rows(loaded))

    assert "| resnet50 | f32 | 1 | 1.00 | 0.99 to 1.01 | 2.00 | 1.98 to 2.02 |" in full
    assert "| 5.00 | 4.95 to 5.05 | 0.10 | 0.05 |" in full


def loaded_generation(timings):
    """ptxc's and each engine's results for `timings`, each a type, a prompt
    length and, for ptxc then the engines in `generation_tables.ENGINES`'
    order, the prompt's and a token's time; `None` for an engine that did
    not run it."""
    files = {name: [] for name in ("ptxc", *generation_tables.ENGINES)}
    for dtype, prompt, *frameworks in timings:
        params = {"model": "qwen3-0.6b", "dtype": dtype, "prompt": prompt, "new": 256}
        case_id = f"generation/qwen3-0.6b/{dtype}/p{prompt}"
        for name, times in zip(files, frameworks, strict=True):
            if times is not None:
                files[name].append(case(f"{case_id}/prompt", params, times[0]))
                files[name].append(case(f"{case_id}/token", params, times[1]))
    docs = [document("generation", name, cases) for name, cases in files.items()]
    return {doc["framework"]["name"]: tables.results(doc) for doc in docs}


def test_the_generation_summary_compares_reading_and_writing_apart():
    loaded = loaded_generation(
        [("bf16", 2048, (80_000.0, 5000.0), (64_000.0, 8000.0), (90_000.0, 4000.0), (1e5, 1e4))]
    )

    summary = generation_tables.summary(generation_tables.rows(loaded))

    reading, writing = summary.split("Writing after it:")
    assert "| qwen3-0.6b | bf16 | 2,048 | 80.00 | 64.00 | 90.00 | 100.00 | 0.80x |" in reading
    assert "| qwen3-0.6b | bf16 | 2,048 | 200.0 | 125.0 | 250.0 | 100.0 | 0.80x |" in writing


def test_a_quantized_model_no_engine_ran_has_only_ptxcs_generation_times():
    loaded = loaded_generation([("int8", 128, (10_000.0, 4000.0), None, None, None)])

    summary = generation_tables.summary(generation_tables.rows(loaded))

    nothing = " | ".join([tables.NONE] * 4)
    assert f"| qwen3-0.6b | int8 | 128 | 10.00 | {nothing} |" in summary
    assert f"| qwen3-0.6b | int8 | 128 | 250.0 | {nothing} |" in summary


def test_the_full_generation_tables_give_each_phase_s_spread():
    loaded = loaded_generation([("bf16", 128, (10_000.0, 5000.0), None, (20_000.0, 1e4), None)])

    full = generation_tables.full(generation_tables.rows(loaded))

    reading, writing = full.split("## Writing a token after it")
    nothing = f"{tables.NONE} | {tables.NONE}"
    ours, theirs = "10.00 | 9.90 to 10.10", "20.00 | 19.80 to 20.20"
    assert f"| 128 | {ours} | {nothing} | {theirs} | {nothing} |" in reading
    ours, theirs = "5.00 | 4.95 to 5.05", "10.00 | 9.90 to 10.10"
    assert f"| 128 | {ours} | {nothing} | {theirs} | {nothing} |" in writing


def test_a_run_that_generated_text_renders_its_tables(tmp_path):
    params = {"model": "qwen3-0.6b", "dtype": "bf16", "prompt": 128, "new": 256}
    token = case("generation/qwen3-0.6b/bf16/p128/token", params, 5000.0, events=["sw_power_cap"])
    write(tmp_path, [document("generation", "ptxc", [token])])
    readme = tmp_path / "README.md"
    readme.write_text("<!-- bench:generation:begin -->\n<!-- bench:generation:end -->\n")

    rendered = render_tables.render(tmp_path, readme)

    assert rendered == ["generation"]
    assert "| 128 | 200.0† |" in readme.read_text()
    page = (tmp_path / "generation.md").read_text()
    assert page.startswith("# Text generation against TensorRT-LLM, vLLM and llama.cpp\n")


def build_document(name, cases, *, dirty=False):
    framework = {"name": name, "version": "1.0", "commit": "abc123def456", "dirty": dirty}
    return {
        "schema": 1,
        "suite": "build",
        "framework": framework,
        "environment": GPU,
        "cases": cases,
    }


def test_the_build_table_sets_ptxcs_compile_and_load_against_tensorrts_builds(tmp_path):
    case_id, params = model_case("resnet50", "f16", 8)
    ptxc = {
        "id": case_id,
        "params": params,
        "compile_seconds": [0.5, 0.4, 0.6],
        "load_seconds": [6.0, 6.2, 5.9],
    }
    engine = {"id": case_id, "params": params, "level_3_seconds": 13.0, "level_5_seconds": 39.0}
    (tmp_path / "build-ptxc.json").write_text(json.dumps(build_document("ptxc", [ptxc])))
    (tmp_path / "build-tensorrt.json").write_text(json.dumps(build_document("tensorrt", [engine])))

    summary = build_tables.summary(build_tables.builds(tmp_path))

    assert "| resnet50 | f16 | 8 | 0.5 | 6.0 | 6.5 | 13.0 | 39.0 | 2.00x | 6.00x |" in summary


def test_builds_from_uncommitted_code_are_refused(tmp_path):
    (tmp_path / "build-ptxc.json").write_text(json.dumps(build_document("ptxc", [], dirty=True)))

    with pytest.raises(tables.RenderError, match="uncommitted"):
        build_tables.builds(tmp_path)


def test_a_run_that_built_nothing_has_no_build_table(tmp_path):
    assert build_tables.builds(tmp_path) is None


def tune_document(cases, *, dirty=False):
    framework = {"name": "ptxc", "version": "0.1.0", "commit": "abc123def456", "dirty": dirty}
    return {
        "schema": 1,
        "suite": "tune",
        "framework": framework,
        "environment": GPU,
        "cases": cases,
    }


def test_the_tuning_table_gives_each_case_s_speed_up_and_tuning_against_tvm(tmp_path):
    resnet = model_case("resnet50", "f32", 8)
    bert = model_case("bert-base", "f32", 1, sequence=128)
    tvm_params = {**resnet[1], "trials": 1008, "trial_budget": 1000, "tuning_seconds": 1500.0}
    documents = [
        document("models", "ptxc", [case(*resnet, 30000.0), case(*bert, 4000.0)]),
        document("models", "ptxc-tuned", [case(*resnet, 15000.0), case(*bert, 4000.0)]),
        document("models", "tvm-metaschedule", [case(resnet[0], tvm_params, 20000.0)]),
    ]
    for doc in documents:
        name = f"models-{doc['framework']['name']}.json"
        (tmp_path / name).write_text(json.dumps(doc))
    tuned = [
        {"id": resnet[0], "params": resnet[1], "trials": 1000, "tuning_seconds": 120.5},
        {"id": bert[0], "params": bert[1], "trials": 1000, "tuning_seconds": 60.0},
    ]
    (tmp_path / "tune-ptxc.json").write_text(json.dumps(tune_document(tuned)))

    found = tuning_tables.rows(tables.load(tmp_path, "models"), tuning_tables.tunings(tmp_path))
    summary = tuning_tables.summary(found)

    none = tables.NONE
    resnet_row = "| resnet50 | f32 | 8 | 30.00 | 15.00 | 2.00x | 20.00 | 1.33x | 1,000 | 120 |"
    bert_row = (
        f"| bert-base, 128 tokens | f32 | 1 | 4.00 | 4.00 | 1.00x | {none} | {none} | 1,000 |"
    )
    assert f"{resnet_row} 1,008 | 1,500 |" in summary
    assert f"{bert_row} 60 | {none} | {none} |" in summary


def test_tuning_from_uncommitted_code_is_refused(tmp_path):
    (tmp_path / "tune-ptxc.json").write_text(json.dumps(tune_document([], dirty=True)))

    with pytest.raises(tables.RenderError, match="uncommitted"):
        tuning_tables.tunings(tmp_path)


def test_a_run_that_tuned_nothing_has_no_tuning_table(tmp_path):
    assert tuning_tables.tunings(tmp_path) is None
