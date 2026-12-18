from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hmac
from pathlib import Path
from typing import Any, Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    Depends,
)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src import config, storage  # noqa: E402
from src.adaptation import (  # noqa: E402
    AdaptationError,
    build_healthy_reference,
    save_healthy_bundle,
)
from src.prediction import (  # noqa: E402
    IncompatibleBundleError,
    InvalidSignalError,
    MissingBundleError,
    condition_mismatch,
    load_motor_bundle,
    prepare_mat_recording,
    predict_vibration,
    safe_upload_name,
)
from src.external_data import (  # noqa: E402
    ExternalDataError,
    read_external_csv,
    safe_external_upload_name,
)
from src.external_adaptation import (  # noqa: E402
    build_external_healthy_reference,
    save_external_healthy_reference,
)


app = FastAPI(title="Motor Fault Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:3000",
    "https://motor-fault-detection.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
storage.initialize_storage()
executor = ThreadPoolExecutor(max_workers=2)
job_lock = threading.Lock()
jobs: dict[str, dict[str, Any]] = {}
STATE_FILE = config.APP_DATA_DIR / "api_state.json"

# Signed authentication tokens
AUTH_SECRET = os.getenv("MFD_AUTH_SECRET")
if not AUTH_SECRET:
    raise RuntimeError("MFD_AUTH_SECRET is not configured.")

token_serializer = URLSafeTimedSerializer(AUTH_SECRET, salt="mfd-auth-v1")
bearer_scheme = HTTPBearer(auto_error=False)
TOKEN_MAX_AGE = 8 * 60 * 60


def create_access_token(role: str, name: str, email: str) -> str:
    return token_serializer.dumps({
        "role": role,
        "name": name,
        "email": email,
    })


def require_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required.")

    try:
        claims = token_serializer.loads(
            credentials.credentials,
            max_age=TOKEN_MAX_AGE,
        )
    except (BadSignature, SignatureExpired):
        raise HTTPException(status_code=401, detail="Invalid or expired session.")

    if not isinstance(claims, dict) or claims.get("role") not in {"USER", "ADMIN"}:
        raise HTTPException(status_code=401, detail="Invalid session.")

    return claims


def require_admin(
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    if claims.get("role") != "ADMIN":
        raise HTTPException(status_code=403, detail="Administrator access required.")

    return claims


def msg(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_state() -> dict[str, Any]:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"profile": None, "history": []}


def write_state(state: dict[str, Any]) -> None:
    config.APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(STATE_FILE)


def envelope(
    value: dict[str, Any],
    errors: Optional[list[dict[str, str]]] = None,
    warnings: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    return {**value, "errors": errors or [], "warnings": warnings or []}


def error_response(code: str, message: str, status: int = 200) -> dict[str, Any]:
    return envelope({}, [msg(code, message)])


def profile_value() -> Optional[dict[str, Any]]:
    return read_state().get("profile")


def normalize_status(value: str) -> str:
    return (
        "POTENTIAL_FAULT"
        if str(value).upper().replace(" ", "_") == "POTENTIAL_FAULT"
        else "HEALTHY"
    )


def condition_items(motor: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for condition in motor.get("operating_conditions", []):
        label = str(condition)
        result.append({
            "id": f"condition-{motor['motor_id']}-{label}",
            "label": label,
            "speedRpm": 0,
            "loadPct": 0,
            "radialForceN": 0,
            "hasReference": storage.motor_bundle_status(motor["motor_id"], label),
        })
    return result


def motor_value(motor: dict[str, Any]) -> dict[str, Any]:
    motor_id = motor["motor_id"]
    state = read_state()
    records = [
        x for x in state.get("history", [])
        if x.get("motorId") == motor_id
    ]
    latest = records[0] if records else None
    return {
        "id": motor_id,
        "name": motor.get("motor_name", ""),
        "type": motor.get("motor_type", ""),
        "location": motor.get("location", ""),
        "notes": motor.get("description", ""),
        "status": normalize_status(latest.get("status", "NOT_CHECKED"))
        if latest else "NOT_CHECKED",
        "lastScore": latest.get("score") if latest else None,
        "threshold": latest.get("threshold") if latest else None,
        "lastChecked": latest.get("checkedAt") if latest else None,
        "conditions": condition_items(motor),
    }


def api_history() -> list[dict[str, Any]]:
    return read_state().get("history", [])


class ProfileUpdate(BaseModel):
    displayName: Optional[str] = None
    email: Optional[str] = None
    avatarColor: Optional[str] = None
    preferences: Optional[dict[str, Any]] = None


class PasswordUpdate(BaseModel):
    current: str
    next: str
    confirm: Optional[str] = None


class MotorInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    name: str
    id: str
    type: str = "Induction motor"
    location: str = ""
    notes: str = ""
    conditions: list[str] = Field(default_factory=list)


class HistoryInput(BaseModel):
    result: dict[str, Any]
    motor_id: str
    motor_name: str
    condition: str


@app.post("/auth/login")
def login(payload: dict[str, Any]) -> dict[str, Any]:
    role = str(payload.get("role", "USER")).upper()
    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip()
    password = str(payload.get("password", ""))

    errors = []

    if role not in {"USER", "ADMIN"}:
        errors.append(msg("INVALID_ROLE", "Select a valid login role."))

    if not name:
        errors.append(msg("NAME_REQUIRED", "Display name is required."))

    if "@" not in email or "." not in email.split("@")[-1]:
        errors.append(msg("EMAIL_INVALID", "Enter a valid email address."))

    if role == "ADMIN":
        configured_password = os.getenv("ADMIN_PASSWORD", "")
        if not configured_password or not hmac.compare_digest(
            password, configured_password
        ):
            errors.append(msg(
                "INVALID_PASSWORD",
                "The administrator password is incorrect.",
            ))

    if errors:
        return envelope({"profile": None, "token": None}, errors)

    state = read_state()
    profile = state.get("profile") or {
        "avatarColor": "#dcecf0",
        "preferences": {
            "rowsPerPage": 10,
            "historyDateRange": "all",
            "timezone": "UTC",
            "density": "comfortable",
        },
        "activity": [],
    }

    profile.update({
        "displayName": name,
        "email": email,
        "role": role,
    })

    profile["activity"] = [
        {
            "id": f"a-{uuid.uuid4().hex}",
            "label": "Signed in",
            "detail": (
                f"Signed in as "
                f"{'Administrator' if role == 'ADMIN' else 'User'}"
            ),
            "createdAt": now(),
        },
        *profile.get("activity", []),
    ][:12]

    state["profile"] = profile
    write_state(state)

    token = create_access_token(role, name, email)
    return envelope({"profile": profile, "token": token})


@app.get("/profile")
def get_profile(
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    profile = profile_value()
    return envelope(
        {"profile": profile},
        [] if profile else [msg("NOT_FOUND", "No profile is stored.")],
    )


@app.put("/profile")
def update_profile(
    payload: ProfileUpdate,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    state = read_state()
    profile = state.get("profile")
    if not profile:
        return error_response("UNAUTHENTICATED", "Sign in first.")
    data = payload.model_dump(exclude_none=True)
    profile.update(data)
    state["profile"] = profile
    write_state(state)
    return envelope({"profile": profile})


@app.put("/profile/password")
def change_password(
    payload: PasswordUpdate,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    valid = (
        bool(payload.current)
        and len(payload.next) >= 8
        and payload.next == payload.confirm
    )
    return envelope(
        {"changed": valid},
        [] if valid else [
            msg(
                "PASSWORD_INVALID",
                "Use a current password and a matching new password "
                "of at least 8 characters.",
            )
        ],
    )


@app.get("/motors")
def get_motors(
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    return envelope({"motors": [motor_value(x) for x in storage.load_motors()]})


@app.get("/motors/{motor_id}")
def get_motor(
    motor_id: str,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    motor = storage.get_motor(motor_id)
    return envelope(
        {"motor": motor_value(motor)} if motor else {"motor": None},
        [] if motor else [msg("NOT_FOUND", "Motor not found.")],
    )


@app.get("/motors/{motor_id}/conditions")
def get_conditions(
    motor_id: str,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    motor = storage.get_motor(motor_id)
    return envelope(
        {"conditions": condition_items(motor)} if motor else {"conditions": []},
        [] if motor else [msg("NOT_FOUND", "Motor not found.")],
    )


@app.post("/motors")
def create_motor(
    payload: MotorInput,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    try:
        motor = storage.add_motor({
            "motor_id": payload.id,
            "motor_name": payload.name,
            "motor_type": payload.type,
            "location": payload.location,
            "description": payload.notes,
            "operating_conditions": payload.conditions,
        })
    except ValueError as exc:
        return error_response("MOTOR_INVALID", str(exc))
    return envelope({"motor": motor_value(motor)})


@app.put("/motors/{motor_id}")
def update_motor(
    motor_id: str,
    payload: MotorInput,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    ok = storage.update_motor(
        motor_id,
        {
            "motor_name": payload.name,
            "motor_type": payload.type,
            "location": payload.location,
            "description": payload.notes,
            "operating_conditions": payload.conditions,
        },
    )
    if not ok:
        return error_response("NOT_FOUND", "Motor not found.")
    return envelope({"motor": motor_value(storage.get_motor(motor_id))})


@app.delete("/motors/{motor_id}")
def delete_motor(
    motor_id: str,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    ok = storage.delete_motor(motor_id, delete_bundles=True)
    state = read_state()
    state["history"] = [
        x for x in state.get("history", [])
        if x.get("motorId") != motor_id
    ]
    write_state(state)
    return envelope(
        {"deleted": ok},
        [] if ok else [msg("NOT_FOUND", "Motor not found.")],
    )


def upload_to_temp(upload: UploadFile) -> Path:
    name = safe_upload_name(upload.filename or "")
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    directory = Path(
        tempfile.mkdtemp(prefix="mfd-upload-", dir=config.UPLOADS_DIR)
    )
    path = directory / name
    try:
        with path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return path


def upload_external_csv_to_temp(upload: UploadFile) -> Path:
    """Save a validated external CSV upload in a temporary directory."""
    name = safe_external_upload_name(upload.filename or "")
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    directory = Path(
        tempfile.mkdtemp(
            prefix="mfd-external-upload-",
            dir=config.UPLOADS_DIR,
        )
    )
    path = directory / name
    try:
        with path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return path


def map_detection(
    result: dict[str, Any],
    bundle: dict[str, Any],
    warnings: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "status": normalize_status(result["status"]),
        "meanAnomalyScore": float(result["mean_anomaly_score"]),
        "medianAnomalyScore": float(result["median_anomaly_score"]),
        "threshold": float(result["threshold"]),
        "percentAboveThreshold": float(result["faulty_window_fraction"]) * 100,
        "numberOfWindows": int(result["number_of_windows"]),
        "windowScores": [
            float(x) for x in result.get("window_scores", [])
        ],
        "referenceQuality": {
            "calibrationFar": float(bundle.get("calibration_far", 0)),
            "thresholdPercentile": int(bundle.get("threshold_percentile", 99)),
            "healthySeconds": float(bundle.get("healthy_duration_s", 0)),
            "windowCount": int(result["number_of_windows"]),
            "fittingRecordings": int(
                bundle.get(
                    "reference_recordings_count",
                    len(bundle.get("reference_recordings", [])),
                )
            ),
            "calibrationRecordings": int(
                bundle.get(
                    "calibration_recordings_count",
                    len(bundle.get("calibration_recordings", [])),
                )
            ),
        },
        "warnings": warnings or [],
        "errors": [],
    }


@app.post("/detect")
def detect(
    motor_id: str = Form(...),
    condition: str = Form(...),
    file: UploadFile = File(...),
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    path = None
    try:
        path = upload_to_temp(file)
        prepared = prepare_mat_recording(path)
        raw = predict_vibration(
            prepared["signal"],
            prepared["original_sampling_rate"],
            motor_id=motor_id,
            operating_condition=condition,
        )
        bundle = load_motor_bundle(motor_id, condition)["bundle"]
        warnings = []
        mismatch = condition_mismatch(file.filename, condition)
        if mismatch:
            warnings.append(msg(
                "CONDITION_MISMATCH",
                (
                    f"Recording condition {mismatch['inferred_condition']} "
                    f"differs from selected condition "
                    f"{mismatch['selected_condition']}; results may be unreliable."
                ),
            ))
        return map_detection(raw, bundle, warnings)

    except InvalidSignalError as exc:
        return {
            "status": "HEALTHY",
            "meanAnomalyScore": 0,
            "medianAnomalyScore": 0,
            "threshold": 0,
            "percentAboveThreshold": 0,
            "numberOfWindows": 0,
            "windowScores": [],
            "referenceQuality": {
                "calibrationFar": 0,
                "thresholdPercentile": 99,
                "healthySeconds": 0,
                "windowCount": 0,
                "fittingRecordings": 0,
                "calibrationRecordings": 0,
            },
            "warnings": [],
            "errors": [msg("INVALID_SIGNAL", str(exc))],
        }

    except MissingBundleError as exc:
        return {
            "status": "HEALTHY",
            "meanAnomalyScore": 0,
            "medianAnomalyScore": 0,
            "threshold": 0,
            "percentAboveThreshold": 0,
            "numberOfWindows": 0,
            "windowScores": [],
            "referenceQuality": {
                "calibrationFar": 0,
                "thresholdPercentile": 99,
                "healthySeconds": 0,
                "windowCount": 0,
                "fittingRecordings": 0,
                "calibrationRecordings": 0,
            },
            "warnings": [],
            "errors": [msg("MISSING_REFERENCE", str(exc))],
        }

    except IncompatibleBundleError as exc:
        return {
            "status": "HEALTHY",
            "meanAnomalyScore": 0,
            "medianAnomalyScore": 0,
            "threshold": 0,
            "percentAboveThreshold": 0,
            "numberOfWindows": 0,
            "windowScores": [],
            "referenceQuality": {
                "calibrationFar": 0,
                "thresholdPercentile": 99,
                "healthySeconds": 0,
                "windowCount": 0,
                "fittingRecordings": 0,
                "calibrationRecordings": 0,
            },
            "warnings": [],
            "errors": [msg("INCOMPATIBLE_REFERENCE", str(exc))],
        }

    finally:
        if path:
            shutil.rmtree(path.parent, ignore_errors=True)


@app.post("/detect-external")
def detect_external(
    motor_id: str = Form(...),
    condition: str = Form(...),
    signal_column: str = Form(...),
    sampling_rate: float = Form(...),
    skiprows: int = Form(0),
    file: UploadFile = File(...),
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    """Detect anomalies in an external CSV vibration recording."""

    path = None
    try:
        path = upload_external_csv_to_temp(file)

        recording = read_external_csv(
            file_path=path,
            signal_column=signal_column,
            sampling_rate=sampling_rate,
            skiprows=skiprows,
        )

        # Check that a healthy reference exists before running inference.
        loaded = load_motor_bundle(motor_id, condition)
        bundle = loaded["bundle"]

        raw = predict_vibration(
            recording["signal"],
            recording["sampling_rate"],
            motor_id=motor_id,
            operating_condition=condition,
        )

        warnings = [
            msg(
                "EXTERNAL_CSV",
                "CSV recording processed using the selected motor and "
                "operating-condition healthy reference.",
            )
        ]

        return map_detection(raw, bundle, warnings)

    except ExternalDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InvalidSignalError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MissingBundleError as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                "No healthy reference exists for this motor and operating "
                f"condition. Adapt the motor using healthy recordings first. Details: {exc}"
            ),
        ) from exc
    except IncompatibleBundleError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The selected healthy reference is incompatible: {exc}",
        ) from exc
    finally:
        if path is not None:
            shutil.rmtree(path.parent, ignore_errors=True)


@app.get("/history")
def get_history(
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    return envelope({"history": api_history()})


@app.get("/history/export")
def export_history(
    claims: dict[str, Any] = Depends(require_user),
) -> PlainTextResponse:
    return PlainTextResponse(
        storage.history_to_csv(storage.load_history()),
        media_type="text/csv",
    )


@app.get("/history/{history_id}")
def get_history_item(
    history_id: str,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    item = next(
        (x for x in api_history() if x["id"] == history_id),
        None,
    )
    return envelope(
        {"historyItem": item} if item else {"historyItem": None},
        [] if item else [msg("NOT_FOUND", "Saved detection not found.")],
    )


@app.post("/history")
def save_history(
    payload: HistoryInput,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    result = payload.result
    item = {
        "id": f"h-{uuid.uuid4().hex}",
        "motorId": payload.motor_id,
        "motorName": payload.motor_name,
        "condition": payload.condition,
        "status": result["status"],
        "score": result["meanAnomalyScore"],
        "threshold": result["threshold"],
        "percentAbove": result["percentAboveThreshold"],
        "checkedAt": now(),
        "result": result,
    }
    state = read_state()
    state.setdefault("history", []).insert(0, item)
    write_state(state)

    storage.save_detection({
        "motor_id": payload.motor_id,
        "motor_name": payload.motor_name,
        "condition": payload.condition,
        "status": result["status"],
        "mean_anomaly_score": result["meanAnomalyScore"],
        "threshold": result["threshold"],
        "faulty_window_fraction": result["percentAboveThreshold"] / 100,
        "number_of_windows": result["numberOfWindows"],
    })
    return envelope({"historyItem": item})


@app.delete("/history/{history_id}")
def delete_history(
    history_id: str,
    claims: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    state = read_state()
    before = len(state.get("history", []))
    state["history"] = [
        x for x in state.get("history", [])
        if x["id"] != history_id
    ]
    write_state(state)
    return envelope({"deleted": before != len(state["history"])})


# ---------------------------------------------------------------------
# Existing MAT healthy-reference adaptation. Kept separate and intact.
# ---------------------------------------------------------------------

def adaptation_job(
    job_id: str,
    motor_id: str,
    condition: str,
    percentile: int,
    reference_paths: list[Path],
    calibration_paths: list[Path],
) -> None:
    steps = [
        {"key": "1", "label": "Validate files", "status": "running"},
        {"key": "2", "label": "Build healthy reference", "status": "pending"},
        {"key": "3", "label": "Summarise results", "status": "pending"},
    ]
    with job_lock:
        if jobs.get(job_id, {}).get("status") == "cancelled":
            return
        jobs[job_id].update({
            "status": "running",
            "progress": 5,
            "steps": steps,
        })

    try:
        motor = storage.get_motor(motor_id)
        if not motor:
            raise AdaptationError("Motor not found.")

        with job_lock:
            if jobs.get(job_id, {}).get("status") == "cancelled":
                return
            jobs[job_id]["steps"][0]["status"] = "done"
            jobs[job_id]["steps"][1]["status"] = "running"
            jobs[job_id]["progress"] = 20

        result = build_healthy_reference(
            reference_paths,
            calibration_paths,
            motor_id=motor_id,
            motor_name=motor["motor_name"],
            operating_condition=condition,
            threshold_percentile=percentile,
        )

        fitting_seconds = sum(
            x["clean_duration_s"]
            for x in result["source_recordings"]
            if x["role"] == "reference-fitting"
        )
        calibration_seconds = sum(
            x["clean_duration_s"]
            for x in result["source_recordings"]
            if x["role"] == "calibration"
        )

        with job_lock:
            if jobs.get(job_id, {}).get("status") == "cancelled":
                return
            jobs[job_id]["steps"][1]["status"] = "done"
            jobs[job_id]["steps"][2]["status"] = "running"
            jobs[job_id]["progress"] = 90
            jobs[job_id].update({
                "status": "done",
                "progress": 100,
                "result": {
                    "healthySecondsFitting": fitting_seconds,
                    "healthySecondsCalibration": calibration_seconds,
                    "windowCountFitting": result["reference_windows"],
                    "windowCountCalibration": result["calibration_windows"],
                    "calibratedThreshold": result["threshold"],
                    "calibrationFar": result["calibration_far"] * 100,
                    "calibrationScores": [],
                    "thresholdPercentile": result["threshold_percentile"],
                },
                "raw": result,
                "errors": [],
                "warnings": [],
                "rejectedFiles": [],
            })
            jobs[job_id]["steps"][2]["status"] = "done"

    except AdaptationError as exc:
        rejected = getattr(exc, "rejected", [])
        with job_lock:
            if jobs.get(job_id, {}).get("status") != "cancelled":
                jobs[job_id].update({
                    "status": "failed",
                    "progress": 100,
                    "errors": [msg("ADAPTATION_FAILED", str(exc))],
                    "rejectedFiles": [
                        msg(
                            "FILE_REJECTED",
                            f"{x.get('file_name', 'recording')}: {x.get('reason', '')}",
                        )
                        for x in rejected
                    ],
                })

    except Exception as exc:
        with job_lock:
            if jobs.get(job_id, {}).get("status") != "cancelled":
                jobs[job_id].update({
                    "status": "failed",
                    "progress": 100,
                    "errors": [msg("ADAPTATION_FAILED", str(exc))],
                })

    finally:
        for path in reference_paths + calibration_paths:
            shutil.rmtree(path.parent, ignore_errors=True)


@app.post("/adaptation")
def start_adaptation(
    motor_id: str = Form(...),
    condition: str = Form(...),
    percentile: int = Form(99),
    reference_files: list[UploadFile] = File(...),
    calibration_files: list[UploadFile] = File(...),
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    try:
        names_a = {
            safe_upload_name(x.filename or "").lower()
            for x in reference_files
        }
        names_b = {
            safe_upload_name(x.filename or "").lower()
            for x in calibration_files
        }
    except (ValueError, InvalidSignalError) as exc:
        return envelope({"jobId": ""}, [msg("INVALID_FILE", str(exc))])

    if names_a & names_b:
        return envelope(
            {"jobId": ""},
            [msg(
                "DUPLICATE_FILE",
                "A recording name appears in both adaptation groups.",
            )],
        )

    job_id = f"adapt-{uuid.uuid4().hex}"
    ref_paths: list[Path] = []
    cal_paths: list[Path] = []

    try:
        for upload in reference_files:
            ref_paths.append(upload_to_temp(upload))
        for upload in calibration_files:
            cal_paths.append(upload_to_temp(upload))
    except Exception as exc:
        for path in ref_paths + cal_paths:
            shutil.rmtree(path.parent, ignore_errors=True)
        return envelope({"jobId": ""}, [msg("INVALID_FILE", str(exc))])

    jobs[job_id] = {
        "jobId": job_id,
        "status": "queued",
        "progress": 0,
        "steps": [],
        "errors": [],
        "warnings": [],
        "rejectedFiles": [],
    }
    executor.submit(
        adaptation_job,
        job_id,
        motor_id,
        condition,
        percentile,
        ref_paths,
        cal_paths,
    )
    return envelope({"jobId": job_id})


@app.get("/adaptation/{job_id}")
def get_adaptation(
    job_id: str,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with job_lock:
        job = jobs.get(job_id)
        if not job:
            return {
                "jobId": job_id,
                "status": "failed",
                "progress": 0,
                "steps": [],
                "errors": [msg("NOT_FOUND", "Adaptation job was not found.")],
                "warnings": [],
            }
        return {
            key: value for key, value in job.items()
            if key != "raw"
        }


@app.delete("/adaptation/{job_id}")
def cancel_adaptation(
    job_id: str,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with job_lock:
        job = jobs.get(job_id)
        if not job or job.get("status") not in {"queued", "running"}:
            return envelope(
                {"cancelled": False},
                [msg("NOT_FOUND", "Running adaptation job was not found.")],
            )
        job["status"] = "cancelled"
        job["errors"] = [msg("CANCELLED", "Adaptation was cancelled.")]
    return envelope({"cancelled": True})


@app.post("/adaptation/{job_id}/save")
def save_adaptation(
    job_id: str,
    overwrite: bool = Query(False),
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with job_lock:
        job = jobs.get(job_id)
        if not job or job.get("status") != "done":
            return envelope(
                {"saved": False, "motorId": "", "condition": ""},
                [msg("NOT_READY", "Adaptation is not complete.")],
            )
        raw = job["raw"]

    try:
        if storage.motor_bundle_status(
            raw["motor_id"],
            raw["operating_condition"],
        ) and not overwrite:
            return envelope(
                {
                    "saved": False,
                    "motorId": raw["motor_id"],
                    "condition": raw["operating_condition"],
                },
                [msg(
                    "BUNDLE_EXISTS",
                    "A reference bundle already exists for this motor and condition. "
                    "Confirm overwrite to replace it.",
                )],
            )

        save_healthy_bundle(raw["bundle"], overwrite=overwrite)
        motor = storage.get_motor(raw["motor_id"])
        conditions = (
            list(motor.get("operating_conditions", []))
            if motor else []
        )
        if raw["operating_condition"] not in conditions:
            conditions.append(raw["operating_condition"])
        storage.update_motor(
            raw["motor_id"],
            {"operating_conditions": conditions},
        )
        return envelope({
            "saved": True,
            "motorId": raw["motor_id"],
            "condition": raw["operating_condition"],
        })

    except AdaptationError as exc:
        return envelope(
            {
                "saved": False,
                "motorId": raw["motor_id"],
                "condition": raw["operating_condition"],
            },
            [msg("SAVE_FAILED", str(exc))],
        )


# ---------------------------------------------------------------------
# New external CSV healthy-reference adaptation API.
# It uses the frozen original CWRU CNN and does not alter MAT routes.
# ---------------------------------------------------------------------

def external_adaptation_job(
    job_id: str,
    motor_id: str,
    condition: str,
    signal_column: str,
    sampling_rate: float,
    skiprows: int,
    percentile: int,
    reference_paths: list[Path],
    calibration_paths: list[Path],
) -> None:
    steps = [
        {"key": "1", "label": "Validate CSV recordings", "status": "running"},
        {
            "key": "2",
            "label": "Build frozen-CNN healthy reference",
            "status": "pending",
        },
        {"key": "3", "label": "Prepare adaptation results", "status": "pending"},
    ]

    try:
        with job_lock:
            if jobs.get(job_id, {}).get("status") == "cancelled":
                return
            jobs[job_id].update({
                "status": "running",
                "progress": 5,
                "steps": steps,
            })

        motor = storage.get_motor(motor_id)
        if not motor:
            raise AdaptationError("Motor not found.")

        with job_lock:
            if jobs.get(job_id, {}).get("status") == "cancelled":
                return
            jobs[job_id]["steps"][0]["status"] = "done"
            jobs[job_id]["steps"][1]["status"] = "running"
            jobs[job_id]["progress"] = 20

        result = build_external_healthy_reference(
            reference_files=reference_paths,
            calibration_files=calibration_paths,
            motor_id=motor_id,
            motor_name=motor["motor_name"],
            operating_condition=condition,
            signal_column=signal_column,
            sampling_rate=sampling_rate,
            threshold_percentile=percentile,
            skiprows=skiprows,
        )

        fitting_seconds = sum(
            item["duration_s"]
            for item in result["source_recordings"]
            if item["role"] == "reference-fitting"
        )
        calibration_seconds = sum(
            item["duration_s"]
            for item in result["source_recordings"]
            if item["role"] == "calibration"
        )

        with job_lock:
            if jobs.get(job_id, {}).get("status") == "cancelled":
                return
            jobs[job_id]["steps"][1]["status"] = "done"
            jobs[job_id]["steps"][2]["status"] = "running"
            jobs[job_id]["progress"] = 90
            jobs[job_id].update({
                "status": "done",
                "progress": 100,
                "result": {
                    "healthySecondsFitting": fitting_seconds,
                    "healthySecondsCalibration": calibration_seconds,
                    "windowCountFitting": result["reference_windows"],
                    "windowCountCalibration": result["calibration_windows"],
                    "calibratedThreshold": result["threshold"],
                    "calibrationFar": result["calibration_far"] * 100,
                    "calibrationScores": [],
                    "thresholdPercentile": result["threshold_percentile"],
                },
                "raw": result,
                "errors": [],
                "warnings": [],
                "rejectedFiles": [],
            })
            jobs[job_id]["steps"][2]["status"] = "done"

    except Exception as exc:
        with job_lock:
            if jobs.get(job_id, {}).get("status") != "cancelled":
                jobs[job_id].update({
                    "status": "failed",
                    "progress": 100,
                    "errors": [
                        msg("EXTERNAL_ADAPTATION_FAILED", str(exc))
                    ],
                    "rejectedFiles": [],
                })

    finally:
        for path in reference_paths + calibration_paths:
            shutil.rmtree(path.parent, ignore_errors=True)


@app.post("/adaptation-external")
def start_external_adaptation(
    motor_id: str = Form(...),
    condition: str = Form(...),
    signal_column: str = Form(...),
    sampling_rate: float = Form(...),
    skiprows: int = Form(0),
    percentile: int = Form(99),
    reference_files: list[UploadFile] = File(...),
    calibration_files: list[UploadFile] = File(...),
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Start healthy-reference adaptation using external CSV files."""

    if not motor_id.strip():
        return envelope(
            {"jobId": ""},
            [msg("MOTOR_REQUIRED", "Select a motor.")],
        )

    if not condition.strip():
        return envelope(
            {"jobId": ""},
            [msg("CONDITION_REQUIRED", "Select an operating condition.")],
        )

    if not signal_column.strip():
        return envelope(
            {"jobId": ""},
            [msg("COLUMN_REQUIRED", "Select a vibration signal column.")],
        )

    if not 0 < sampling_rate <= config.TARGET_SAMPLING_RATE:
        return envelope(
            {"jobId": ""},
            [msg(
                "INVALID_SAMPLING_RATE",
                "Sampling rate must be greater than zero and at most 12,000 Hz.",
            )],
        )

    if not 0 <= percentile <= 100:
        return envelope(
            {"jobId": ""},
            [msg(
                "INVALID_PERCENTILE",
                "Threshold percentile must be between 0 and 100.",
            )],
        )

    if skiprows < 0:
        return envelope(
            {"jobId": ""},
            [msg("INVALID_SKIPROWS", "Skipped rows cannot be negative.")],
        )

    if not reference_files or not calibration_files:
        return envelope(
            {"jobId": ""},
            [msg(
                "FILES_REQUIRED",
                "Upload at least one reference CSV and one separate calibration CSV.",
            )],
        )

    motor = storage.get_motor(motor_id)
    if not motor:
        return envelope(
            {"jobId": ""},
            [msg("MOTOR_NOT_FOUND", "The selected motor was not found.")],
        )

    try:
        reference_names_list = [
            safe_external_upload_name(upload.filename or "").lower()
            for upload in reference_files
        ]
        calibration_names_list = [
            safe_external_upload_name(upload.filename or "").lower()
            for upload in calibration_files
        ]
    except ExternalDataError as exc:
        return envelope(
            {"jobId": ""},
            [msg("INVALID_CSV", str(exc))],
        )

    if len(set(reference_names_list)) != len(reference_names_list):
        return envelope(
            {"jobId": ""},
            [msg(
                "DUPLICATE_FILE",
                "The reference group contains duplicate CSV filenames.",
            )],
        )

    if len(set(calibration_names_list)) != len(calibration_names_list):
        return envelope(
            {"jobId": ""},
            [msg(
                "DUPLICATE_FILE",
                "The calibration group contains duplicate CSV filenames.",
            )],
        )

    if set(reference_names_list) & set(calibration_names_list):
        return envelope(
            {"jobId": ""},
            [msg(
                "DUPLICATE_FILE",
                "A recording cannot be used in both reference and calibration groups.",
            )],
        )

    job_id = f"external-adapt-{uuid.uuid4().hex}"
    reference_paths: list[Path] = []
    calibration_paths: list[Path] = []

    try:
        for upload in reference_files:
            reference_paths.append(upload_external_csv_to_temp(upload))

        for upload in calibration_files:
            calibration_paths.append(upload_external_csv_to_temp(upload))

        with job_lock:
            jobs[job_id] = {
                "jobId": job_id,
                "status": "queued",
                "progress": 0,
                "steps": [],
                "errors": [],
                "warnings": [],
                "rejectedFiles": [],
            }

        executor.submit(
            external_adaptation_job,
            job_id,
            motor_id,
            condition,
            signal_column,
            sampling_rate,
            skiprows,
            percentile,
            reference_paths,
            calibration_paths,
        )

    except Exception as exc:
        for path in reference_paths + calibration_paths:
            shutil.rmtree(path.parent, ignore_errors=True)
        return envelope(
            {"jobId": ""},
            [msg("UPLOAD_FAILED", str(exc))],
        )

    return envelope({"jobId": job_id})


@app.get("/adaptation-external/{job_id}")
def get_external_adaptation(
    job_id: str,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Get external CSV adaptation progress and results."""

    with job_lock:
        job = jobs.get(job_id)
        if not job:
            return {
                "jobId": job_id,
                "status": "failed",
                "progress": 0,
                "steps": [],
                "errors": [
                    msg("NOT_FOUND", "External adaptation job was not found.")
                ],
                "warnings": [],
            }
        return {
            key: value for key, value in job.items()
            if key != "raw"
        }


@app.delete("/adaptation-external/{job_id}")
def cancel_external_adaptation(
    job_id: str,
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Cancel a queued or running external CSV adaptation."""

    with job_lock:
        job = jobs.get(job_id)
        if not job or job.get("status") not in {"queued", "running"}:
            return envelope(
                {"cancelled": False},
                [msg(
                    "NOT_FOUND",
                    "Running external adaptation job was not found.",
                )],
            )
        job["status"] = "cancelled"
        job["errors"] = [
            msg("CANCELLED", "External adaptation was cancelled.")
        ]

    return envelope({"cancelled": True})


@app.post("/adaptation-external/{job_id}/save")
def save_external_adaptation(
    job_id: str,
    overwrite: bool = Query(False),
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """Save a completed external CSV healthy-reference bundle."""

    with job_lock:
        job = jobs.get(job_id)
        if not job or job.get("status") != "done":
            return envelope(
                {"saved": False, "motorId": "", "condition": ""},
                [msg("NOT_READY", "External adaptation is not complete.")],
            )
        raw = job["raw"]

    motor_id = raw["motor_id"]
    condition = raw["operating_condition"]

    if storage.motor_bundle_status(motor_id, condition) and not overwrite:
        return envelope(
            {
                "saved": False,
                "motorId": motor_id,
                "condition": condition,
            },
            [msg(
                "BUNDLE_EXISTS",
                "A reference bundle already exists for this motor and condition. "
                "Confirm overwrite to replace it.",
            )],
        )

    try:
        save_external_healthy_reference(raw, overwrite=overwrite)

        motor = storage.get_motor(motor_id)
        conditions = (
            list(motor.get("operating_conditions", []))
            if motor else []
        )
        if condition not in conditions:
            conditions.append(condition)

        storage.update_motor(
            motor_id,
            {"operating_conditions": conditions},
        )

        return envelope({
            "saved": True,
            "motorId": motor_id,
            "condition": condition,
        })

    except Exception as exc:
        return envelope(
            {
                "saved": False,
                "motorId": motor_id,
                "condition": condition,
            },
            [msg("SAVE_FAILED", str(exc))],
        )


@app.get("/validation")
def validation(
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    rows = []
    try:
        with config.CONSOLIDATED_RESULTS_PATH.open(
            newline="",
            encoding="utf-8",
        ) as handle:
            for row in csv.DictReader(handle):
                evaluation = " · ".join(
                    x for x in (
                        row.get("dataset"),
                        row.get("evaluation"),
                        row.get("operating_condition"),
                    )
                    if x and x != "Combined"
                )
                rows.extend([
                    {
                        "evaluation": evaluation,
                        "type": "Balanced accuracy",
                        "balancedAccuracy": float(
                            row.get("balanced_accuracy") or 0
                        ) * 100,
                    },
                    {
                        "evaluation": evaluation,
                        "type": "Fault recall",
                        "faultRecall": float(
                            row.get("fault_recall") or 0
                        ) * 100,
                    },
                    {
                        "evaluation": evaluation,
                        "type": "False alarm rate",
                        "falseAlarmRate": float(
                            row.get("healthy_false_alarm_rate") or 0
                        ) * 100,
                    },
                ])
    except OSError:
        return envelope(
            {"rows": []},
            [msg("NOT_FOUND", "Validation results file was not found.")],
        )
    except (TypeError, ValueError) as exc:
        return envelope(
            {"rows": []},
            [msg(
                "INVALID_RESULTS",
                f"Validation results could not be parsed: {exc}",
            )],
        )
    return envelope({"rows": rows})


@app.get("/system-info")
def system_info(
    claims: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return envelope({
        "info": {
            "modelParameters": 11298,
            "bundleSizeMb": 0.086,
            "inferenceMs": 2.0,
            "methodSummary": (
                "Frozen CNN, healthy reference, Ledoit-Wolf covariance, "
                "calibrated threshold"
            ),
            "versions": [
                {"label": "Backend", "value": "FastAPI"},
                {"label": "Model bundle", "value": "Paderborn deployment bundle"},
            ],
        }
    })
