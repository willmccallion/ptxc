"""Reference outputs and baseline benchmarks for ptxc."""

import os

# ONNX Runtime sends usage data to Microsoft unless this is set before it loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
