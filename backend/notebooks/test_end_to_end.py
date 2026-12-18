import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaptation import build_healthy_reference, save_healthy_bundle, AdaptationError
from src.prediction import (
    prepare_mat_recording, predict_vibration, condition_mismatch, InvalidSignalError,
)

CONDITION = "N15_M07_F10"
PB = ROOT / "data" / "paderborn"

# 1. Build and save the K002 reference
k002 = sorted(f for f in PB.rglob("*K002*.mat")
              if f.name.startswith(CONDITION + "_") and f.name != "N15_M07_F10_K002_3.mat")
half = len(k002) // 2
result = build_healthy_reference(
    reference_files=k002[:half], calibration_files=k002[half:],
    motor_id="test-k002", motor_name="Test K002",
    operating_condition=CONDITION, threshold_percentile=99,
)
saved = save_healthy_bundle(result["bundle"], overwrite=True)
print("Saved bundle:", saved)
print("Threshold:", round(result["threshold"], 2), " calibration FAR:", round(result["calibration_far"], 4))

# 2. Detect recordings from OTHER bearings, same condition
def pick(code, n=3):
    return sorted(f for f in PB.rglob(f"*{CONDITION}_{code}_*.mat"))[:n]

tests = [("K003 healthy", f) for f in pick("K003")] + \
        [("KA03 outer-race fault", f) for f in pick("KA03")] + \
        [("KI03 inner-race fault", f) for f in pick("KI03")]

bundle_path = saved if isinstance(saved, (str, Path)) else None
for label, f in tests:
    try:
        rec = prepare_mat_recording(f)
        out = predict_vibration(
            rec["signal"], rec["original_sampling_rate"],
            motor_id="test-k002", operating_condition=CONDITION,
        )
        print(f"\n{label}: {f.name}")
        print("  clean duration:", round(rec["clean_duration_s"], 2), "s")
        for k, v in out.items():
            if isinstance(v, (int, float, str, bool)):
                print(f"  {k}: {v}")
            else:
                print(f"  {k}: <{type(v).__name__}>")
    except (InvalidSignalError, AdaptationError) as e:
        print(f"\n{label}: {f.name} -> rejected: {e}")

# 3. Condition-mismatch warning
print("\nMismatch check:", condition_mismatch("N09_M07_F10_KA03_1.mat", CONDITION))