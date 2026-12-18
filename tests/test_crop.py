"""Automated verification tests for SmartCrop AI."""
from __future__ import annotations

import pickle
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "smart_crop_rf.pkl"
with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)


def test_crop_recommendations():
    # 1. Classic Rice profile (high rainfall + high humidity + moderate N)
    r1 = MODEL.recommend({"N": 82, "P": 48, "K": 40, "temperature": 24.0, "humidity": 83.0, "ph": 6.4, "rainfall": 240.0})
    assert r1["recommended_crop"] == "Rice", f"Expected Rice, got {r1}"
    assert len(r1["validation_warnings"]) == 0

    # 2. Classic Cotton profile (high N, low K, moderate rainfall)
    r2 = MODEL.recommend({"N": 120, "P": 46, "K": 20, "temperature": 24.0, "humidity": 80.0, "ph": 6.9, "rainfall": 80.0})
    assert r2["recommended_crop"] == "Cotton", f"Expected Cotton, got {r2}"

    # 3. Out-of-range input produces clear user-facing validation warning
    r3 = MODEL.recommend({"N": 80, "P": 48, "K": 40, "temperature": 60.0, "humidity": 82.0, "ph": 12.0, "rainfall": 200.0})
    assert len(r3["validation_warnings"]) == 2, f"Expected 2 range warnings, got {r3['validation_warnings']}"

    print("ALL SMARTCROP TESTS PASSED:", {
        "rice_top3": r1["top_3"],
        "cotton_top3": r2["top_3"],
        "range_warnings": r3["validation_warnings"],
    })


if __name__ == "__main__":
    test_crop_recommendations()
