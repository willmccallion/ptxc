"""Loads the package before any test module loads ONNX Runtime, whose
telemetry the package turns off."""

import ptxc_baselines  # noqa: F401
