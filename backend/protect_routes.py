from pathlib import Path
import re
import shutil

path = Path("backend/main.py")
source = path.read_text(encoding="utf-8")
updated = source

replacements = {
    "def detect(motor_id: str = Form(...), condition: str = Form(...), file: UploadFile = File(...)) -> dict[str, Any]:":
    "def detect(motor_id: str = Form(...), condition: str = Form(...), file: UploadFile = File(...), claims: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:",

    "def get_history() -> dict[str, Any]:":
    "def get_history(claims: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:",

    "def export_history() -> PlainTextResponse:":
    "def export_history(claims: dict[str, Any] = Depends(require_user)) -> PlainTextResponse:",

    "def get_history_item(history_id: str) -> dict[str, Any]:":
    "def get_history_item(history_id: str, claims: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:",

    "def save_history(payload: HistoryInput) -> dict[str, Any]:":
    "def save_history(payload: HistoryInput, claims: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:",

    "def delete_history(history_id: str) -> dict[str, Any]:":
    "def delete_history(history_id: str, claims: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:",

    "def get_adaptation(job_id: str) -> dict[str, Any]:":
    "def get_adaptation(job_id: str, claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:",

    "def cancel_adaptation(job_id: str) -> dict[str, Any]:":
    "def cancel_adaptation(job_id: str, claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:",

    "def save_adaptation(job_id: str, overwrite: bool = Query(False)) -> dict[str, Any]:":
    "def save_adaptation(job_id: str, overwrite: bool = Query(False), claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:",

    "def validation() -> dict[str, Any]:":
    "def validation(claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:",

    "def system_info() -> dict[str, Any]:":
    "def system_info(claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:",
}

for old, new in replacements.items():
    count = updated.count(old)
    if count != 1:
        raise SystemExit(f"STOPPED: Expected exactly one match for: {old}\nFound: {count}")
    updated = updated.replace(old, new, 1)

pattern = r"def start_adaptation\((.*?)\)\s*-> dict\[str, Any\]:"

def protect_adaptation(match):
    params = match.group(1)
    if "claims:" in params:
        raise SystemExit("STOPPED: start_adaptation already appears to have an access check.")
    return (
        "def start_adaptation("
        + params
        + ", claims: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:"
    )

updated, count = re.subn(pattern, protect_adaptation, updated, count=1, flags=re.DOTALL)
if count != 1:
    raise SystemExit(f"STOPPED: Could not safely identify start_adaptation signature. Matches: {count}")

backup = path.with_name("main_before_remaining_route_protection.py")
if backup.exists():
    raise SystemExit(f"STOPPED: Backup already exists: {backup}")

shutil.copy2(path, backup)
path.write_text(updated, encoding="utf-8")

print("SUCCESS: Remaining route access checks added.")
print(f"Backup created: {backup}")
