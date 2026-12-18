import sys, io, contextlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaptation import build_healthy_reference, save_healthy_bundle
from src.prediction import prepare_mat_recording, predict_vibration, InvalidSignalError

COND = "N15_M07_F10"
PB = ROOT / "data" / "paderborn"

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

def valid(files):
    out = []
    for f in files:
        try:
            quiet(prepare_mat_recording, f)
            out.append(f)
        except InvalidSignalError:
            print("  skipped (short/invalid):", f.name)
    return out

def get(code):
    return sorted(PB.rglob(f"{COND}_{code}_*.mat"))

k002 = valid(get("K002"))
k003 = valid(get("K003"))
half = len(k003) // 2
calib, healthy_test = k003[:half], k003[half:]
print(f"K002 fitting: {len(k002)}  K003 calibration: {len(calib)}  K003 test: {len(healthy_test)}")

res = quiet(build_healthy_reference,
    reference_files=k002, calibration_files=calib,
    motor_id="test-k002b", motor_name="Test K002b",
    operating_condition=COND, threshold_percentile=99)
quiet(save_healthy_bundle, res["bundle"], overwrite=True)
print(f"Threshold: {res['threshold']:.1f}   calibration FAR: {res['calibration_far']:.4f}")

def run(label, files):
    for f in files:
        rec = quiet(prepare_mat_recording, f)
        o = quiet(predict_vibration, rec["signal"], rec["original_sampling_rate"],
                  motor_id="test-k002b", operating_condition=COND)
        print(f"{label:14s} {f.name:28s} {o['status']:16s} "
              f"windows above: {o['faulty_window_fraction']*100:5.1f}%  mean score: {o['mean_anomaly_score']:.0f}")

run("K003 healthy", healthy_test)
run("KA03 outer", valid(get("KA03"))[:6])
run("KI03 inner", valid(get("KI03"))[:6])