
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config


_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


# =====================================================
# HISTORY STRUCTURE
# =====================================================

HISTORY_COLUMNS = [
    "timestamp",
    "motor_id",
    "motor_name",
    "condition",
    "file_name",
    "status",
    "anomaly_score",
    "threshold",
    "faulty_window_fraction",
    "number_of_windows",
]


# =====================================================
# INITIALIZE APPLICATION STORAGE
# =====================================================

def initialize_storage():
    """Create required application folders and data files."""

    config.APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    config.BUNDLES_DIR.mkdir(parents=True, exist_ok=True)

    if not config.MOTORS_FILE.exists():
        save_motors([])

    if not config.HISTORY_FILE.exists():
        pd.DataFrame(
            columns=HISTORY_COLUMNS
        ).to_csv(config.HISTORY_FILE, index=False)


# =====================================================
# MOTOR STORAGE
# =====================================================

def load_motors():
    """Load registered motors from JSON."""

    initialize_storage()

    try:
        with open(config.MOTORS_FILE, "r", encoding="utf-8") as file:
            motors = json.load(file)

        if not isinstance(motors, list):
            return []

        normalized = []
        for motor in motors:
            if not isinstance(motor, dict):
                continue
            motor_id = str(motor.get("motor_id", "")).strip()
            if not motor_id:
                continue

            motor["motor_id"] = motor_id
            motor["motor_name"] = str(
                motor.get("motor_name", "")
            ).strip()
            motor["motor_type"] = str(
                motor.get("motor_type", motor.get("type", ""))
            ).strip()
            motor["location"] = str(
                motor.get("location", "")
            ).strip()
            motor["description"] = str(
                motor.get("description", motor.get("notes", ""))
            ).strip()

            conditions = motor.get("operating_conditions", [])
            if not isinstance(conditions, list):
                conditions = []
            motor["operating_conditions"] = normalize_operating_conditions(
                conditions
            )
            normalized.append(motor)

        return normalized

    except (json.JSONDecodeError, OSError):
        return []


def save_motors(motors):
    """Save registered motor information."""

    config.APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(config.MOTORS_FILE, "w", encoding="utf-8") as file:
        json.dump(motors, file, indent=4)


def normalize_operating_conditions(conditions):
    """Normalize and deduplicate operating-condition names."""

    if not isinstance(conditions, (list, tuple, set)):
        return []

    normalized = []
    seen = set()
    for condition in conditions:
        name = str(condition).strip()
        if not name:
            continue
        key = name.lower()
        if key not in seen:
            normalized.append(name)
            seen.add(key)
    return normalized


def validate_motor(motor):
    """Validate required motor fields and return normalized motor data."""

    motor_id = str(motor.get("motor_id", "")).strip()
    motor_name = str(motor.get("motor_name", "")).strip()

    if not motor_id:
        raise ValueError("Motor ID cannot be empty.")
    if not motor_name:
        raise ValueError("Motor name cannot be empty.")
    if len(motor_id) > 80:
        raise ValueError("Motor ID must contain 80 characters or fewer.")

    return {
        "motor_id": motor_id,
        "motor_name": motor_name,
        "motor_type": str(motor.get("motor_type", "")).strip(),
        "location": str(motor.get("location", "")).strip(),
        "description": str(motor.get("description", "")).strip(),
        "operating_conditions": normalize_operating_conditions(
            motor.get("operating_conditions", [])
        ),
    }


def get_motor(motor_id):
    """Return one motor by ID, with a case-insensitive lookup."""

    lookup = str(motor_id).strip().lower()
    for motor in load_motors():
        if str(motor.get("motor_id", "")).strip().lower() == lookup:
            return motor
    return None


def add_motor(motor):
    """Register a new motor with a unique motor ID."""

    motors = load_motors()

    normalized = validate_motor(motor)
    motor_id = normalized["motor_id"]

    if any(
        str(item.get("motor_id", "")).strip().lower() == motor_id.lower()
        for item in motors
        if isinstance(item, dict)
    ):
        raise ValueError("This Motor ID is already registered.")

    normalized["created_at"] = datetime.now().isoformat(timespec="seconds")
    normalized["updated_at"] = normalized["created_at"]

    motors.append(normalized)
    save_motors(motors)
    return normalized


def update_motor(motor_id, updated_data):
    """Update an existing motor."""

    motors = load_motors()

    lookup = str(motor_id).strip().lower()

    for motor in motors:
        if str(motor.get("motor_id", "")).strip().lower() == lookup:
            merged = dict(motor)
            merged.update(updated_data)
            normalized = validate_motor(merged)
            normalized["motor_id"] = motor["motor_id"]
            normalized["created_at"] = motor.get("created_at")
            normalized["updated_at"] = datetime.now().isoformat(
                timespec="seconds"
            )
            motor.clear()
            motor.update(normalized)
            save_motors(motors)
            return True
    return False


def _safe_folder_name(value):
    """Mirror adaptation bundle filename sanitization for storage safety."""

    text = _UNSAFE_FILENAME.sub("_", str(value).strip())
    text = text.strip("._")
    if not text or text in {".", ".."}:
        return None
    return text[:80]


def motor_bundle_folder(motor_id):
    """Return the application bundle folder for a motor, or None."""

    safe_motor = _safe_folder_name(motor_id)
    if not safe_motor:
        return None

    root = config.BUNDLES_DIR.resolve()
    folder = (root / safe_motor).resolve()

    try:
        folder.relative_to(root)
    except ValueError:
        return None
    return folder


def motor_bundle_status(motor_id, operating_condition):
    """Report whether an application bundle exists for one motor-condition pair."""

    safe_condition = _safe_folder_name(operating_condition)
    folder = motor_bundle_folder(motor_id)
    if not folder or not safe_condition:
        return False
    return (folder / f"{safe_condition}.pth").is_file()


def list_motor_bundle_status(motor_id):
    """Return bundle availability for the motor's stored conditions."""

    motor = get_motor(motor_id)
    if not motor:
        return {}
    return {
        condition: motor_bundle_status(motor_id, condition)
        for condition in motor.get("operating_conditions", [])
    }


def delete_motor(motor_id, delete_bundles=False):
    """Delete a motor safely, optionally deleting only its app bundles."""

    motors = load_motors()
    lookup = str(motor_id).strip().lower()

    updated_motors = [
        motor for motor in motors
        if str(motor.get("motor_id", "")).strip().lower() != lookup
    ]

    if len(updated_motors) == len(motors):
        return False

    save_motors(updated_motors)

    if delete_bundles:
        folder = motor_bundle_folder(motor_id)
        if folder and folder.is_dir():
            root = config.BUNDLES_DIR.resolve()
            models_root = config.MODELS_DIR.resolve()
            try:
                folder.relative_to(root)
                if folder == models_root or models_root in folder.parents:
                    raise ValueError
            except ValueError:
                return True

            for bundle_file in folder.glob("*.pth"):
                if bundle_file.is_file():
                    bundle_file.unlink()

            try:
                folder.rmdir()
            except OSError:
                pass

    return True


# =====================================================
# DETECTION HISTORY
# =====================================================

def load_history():
    """Load detection history as a DataFrame."""

    initialize_storage()

    try:
        history = pd.read_csv(config.HISTORY_FILE)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError,
    ):
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    known_columns = set(HISTORY_COLUMNS)
    if not known_columns.intersection(set(history.columns)):
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = None
    return history


def save_detection(result):
    """Append one detection result to history."""

    initialize_storage()

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "motor_id": result.get("motor_id", ""),
        "motor_name": result.get("motor_name", ""),
        "condition": result.get("condition", ""),
        "file_name": result.get("file_name", ""),
        "status": result.get("status", ""),
        "anomaly_score": result.get("mean_anomaly_score", None),
        "threshold": result.get("threshold", None),
        "faulty_window_fraction": result.get(
            "faulty_window_fraction", None
        ),
        "number_of_windows": result.get(
            "number_of_windows", None
        ),
    }

    history = load_history()

    history = pd.concat(
        [history, pd.DataFrame([record])],
        ignore_index=True
    )

    history.to_csv(config.HISTORY_FILE, index=False)


def filter_history(
    history,
    motor="All",
    condition="All",
    status="All",
    date_range=None,
):
    """Apply read-only detection-history filters in one consistent function."""

    if history is None:
        frame = pd.DataFrame(columns=HISTORY_COLUMNS)
    elif isinstance(history, pd.DataFrame):
        frame = history.copy()
    else:
        frame = pd.DataFrame(history)

    for column in HISTORY_COLUMNS:
        if column not in frame.columns:
            frame[column] = None

    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"],
        errors="coerce",
    )

    motor_label = str(motor or "All")
    if motor_label != "All":
        motor_ids = frame["motor_id"].fillna("").astype(str)
        motor_names = frame["motor_name"].fillna("").astype(str)
        motor_matches = (
            motor_ids.eq(motor_label)
            | motor_names.eq(motor_label)
        )
        frame = frame[motor_matches]

    condition_label = str(condition or "All")
    if condition_label != "All":
        frame = frame[
            frame["condition"].fillna("").astype(str).eq(condition_label)
        ]

    status_label = str(status or "All").strip().upper()
    if status_label != "ALL":
        normalized_status = (
            frame["status"]
            .fillna("")
            .astype(str)
            .str.upper()
            .str.replace("_", " ", regex=False)
            .str.strip()
        )
        expected = "POTENTIAL FAULT" if status_label == "POTENTIAL FAULT" else "HEALTHY"
        frame = frame[normalized_status.eq(expected)]

    if date_range:
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_date, end_date = date_range
            if start_date is not None:
                start = pd.Timestamp(start_date)
                frame = frame[
                    frame["timestamp"].notna()
                    & (frame["timestamp"] >= start)
                ]
            if end_date is not None:
                end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
                frame = frame[
                    frame["timestamp"].notna()
                    & (frame["timestamp"] < end)
                ]

    return frame


def history_to_csv(history) -> str:
    """Serialize a filtered history DataFrame for CSV download."""

    frame = history.copy() if isinstance(history, pd.DataFrame) else pd.DataFrame(history)
    for column in HISTORY_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[HISTORY_COLUMNS]

    timestamp = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["timestamp"] = timestamp.dt.strftime("%Y-%m-%d %H:%M:%S")
    frame["timestamp"] = frame["timestamp"].where(timestamp.notna(), "")

    return frame.to_csv(index=False)
