import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaptation import build_healthy_reference, AdaptationError

CONDITION = "N15_M07_F10"
files = sorted(
    f for f in ROOT.joinpath("data", "paderborn").rglob("*K002*.mat")
    if f.name.startswith(CONDITION + "_")
    and f.name != "N15_M07_F10_K002_3.mat"      # known: valid segment only 1.3 s
)
print("Files used:", len(files))

half = len(files) // 2
reference_files = files[:half]
calibration_files = files[half:]
print("Fitting:", len(reference_files), "Calibration:", len(calibration_files))

try:
    result = build_healthy_reference(
        reference_files=reference_files,
        calibration_files=calibration_files,
        motor_id="test-k002",
        motor_name="Test K002",
        operating_condition=CONDITION,
        threshold_percentile=99,
    )
except AdaptationError as e:
    print("Adaptation stopped:\n", e)
    raise SystemExit

print("Result type:", type(result))
if isinstance(result, dict):
    for key, value in result.items():
        if isinstance(value, (int, float, str)):
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: <{type(value).__name__}>")