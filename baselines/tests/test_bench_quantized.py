"""The quantized cases' check, without a GPU."""

import numpy as np

from ptxc_baselines import bench_quantized


def test_a_baseline_as_far_from_f32_as_onnx_runtime_passes():
    f32 = [np.zeros(200)]
    ort = [np.linspace(0, 1, 200)]

    assert bench_quantized.strays_further([ort[0] * 1.2], ort, f32) is None


def test_a_baseline_further_from_f32_than_the_margin_names_its_output():
    f32 = [np.zeros(4), np.zeros(200)]
    ort = [np.ones(4), np.linspace(0, 1, 200)]
    actual = [np.ones(4), np.linspace(0, 1, 200) * 1.5]

    problem = bench_quantized.strays_further(actual, ort, f32)

    assert problem is not None and problem.startswith("output 1 strays")


def test_the_error_spread_is_the_median_and_99th_percentile():
    median, p99 = bench_quantized.error_spread(np.arange(101.0), np.zeros(101))

    assert (median, p99) == (50.0, 99.0)
