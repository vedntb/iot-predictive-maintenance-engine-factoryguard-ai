import sys
from pathlib import Path

import numpy as np

# Allow importing project modules from ./src when running pytest.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from api_server import _build_feature_row_from_history


def _expected_feature_columns() -> list[str]:
    cols = []
    sensors = ["vibration", "temperature", "pressure"]
    cols.extend(sensors)
    for s in sensors:
        for lag in [1, 2]:
            cols.append(f"{s}_lag{lag}")
    for s in sensors:
        for w in [1, 4, 8]:
            cols.append(f"{s}_roll_mean_{w}h")
            cols.append(f"{s}_roll_std_{w}h")
    for s in sensors:
        for span in [4, 8]:
            cols.append(f"{s}_ema_{span}")
    return cols


def test_build_feature_row_matches_expected_shape_and_no_nan(monkeypatch):
    expected = _expected_feature_columns()

    # api_server computes row ordered by FEATURE_COLUMNS, so we patch it for the test.
    import api_server as mod

    monkeypatch.setattr(mod, "FEATURE_COLUMNS", expected, raising=True)

    rng = np.random.default_rng(0)
    n = 9
    history = {
        "vibration": rng.normal(0.5, 0.1, size=n).astype(float).tolist(),
        "temperature": rng.normal(60, 2.0, size=n).astype(float).tolist(),
        "pressure": rng.normal(0.7, 0.05, size=n).astype(float).tolist(),
    }

    row = _build_feature_row_from_history(history)
    assert row.shape == (1, len(expected))
    assert row.isna().sum().sum() == 0

