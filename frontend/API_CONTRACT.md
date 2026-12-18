# API contract

Base URL is `VITE_API_URL`. Responses include `errors` and `warnings` arrays where applicable. The frontend is display-only: it does not implement ML logic or read `.mat` contents.

## Authentication and profile
- `POST /auth/login` accepts `{ role, name, email, password? }` and returns `{ profile, errors, warnings }`.
- `GET /profile` returns `{ profile: Profile, errors, warnings }`.
- `PUT /profile` accepts editable display name, email, avatar color, and preferences and returns the updated profile.
- `PUT /profile/password` accepts `{ current, next, confirm }` and returns `{ changed, errors, warnings }`.

## Motors
- `GET /motors` returns `{ motors: Motor[], errors, warnings }`.
- `GET /motors/{id}` returns `{ motor: Motor, errors, warnings }`.
- `POST /motors`, `PUT /motors/{id}`, and `DELETE /motors/{id}` create, update, or remove a motor. Deleting a motor also removes its references and history.
- `GET /motors/{id}/conditions` returns the motor conditions.

## Adaptation and detection
- `POST /adaptation` is multipart form data with `motor_id`, `condition`, `percentile`, `reference_files[]`, and `calibration_files[]`.
- `GET /adaptation/{job_id}` returns job status, steps, progress, result, rejected files, errors, and warnings.
- `DELETE /adaptation/{job_id}` cancels a running job. `POST /adaptation/{job_id}/save` persists its reference.
- `POST /detect` is multipart form data with `motor_id`, `condition`, and the raw `file`. It returns a `DetectionResult`.

## History
- `GET /history` returns `{ history: HistoryItem[], errors, warnings }`.
- `GET /history/{id}` returns `{ historyItem: HistoryItem, errors, warnings }`.
- `POST /history` accepts the result payload and motor/condition identity and returns the saved item.
- `DELETE /history/{id}` removes a saved detection.
- `GET /history/export` may return the filtered history as CSV.

## Reported project results
`GET /validation` returns the static validation rows. `GET /system-info` returns the reported values: 11,298 parameters, 0.086 MB bundle size, and 2.0 ms mean inference.

## Mock persistence
When `VITE_USE_MOCK` is true, all user-created profile, preferences, activity, motors, references, adaptation outcomes, and history are stored in the versioned localStorage key `mfd-demo-store-v2`. Initial operational data is empty. `bad.mat` is rejected and condition-mismatch warnings are derived from the selected file name.
