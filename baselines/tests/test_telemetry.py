"""ONNX Runtime sends nothing about the runs it is part of."""

import os
import subprocess
import sys


def test_loading_onnx_runtime_through_the_package_starts_no_telemetry(tmp_path):
    # With nowhere to keep its device id, telemetry that starts says so.
    environment = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    nowhere = {"HOME": "/dev/null", "XDG_CACHE_HOME": "/dev/null", "XDG_DATA_HOME": "/dev/null"}

    loaded = subprocess.run(
        [sys.executable, "-c", "import ptxc_baselines.reference"],
        env=environment | nowhere,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "telemetry" not in loaded.stderr
