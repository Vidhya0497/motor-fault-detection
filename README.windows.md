# Motor Fault Detection — Windows setup

This package contains the verified ML backend and the React frontend. The existing prediction, adaptation, notebook, and model files are used as-is; the FastAPI layer only adapts them to the frontend API contract.

## Prerequisites

Install Python 3.11+ and Node.js 18+ on Windows. Open PowerShell in the project root (the directory containing `backend` and `frontend`).

## Backend

```powershell
cd backend
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:ADMIN_PASSWORD = "demo-admin"
uvicorn backend.main:app --port 8000
```

Keep the backend terminal running. The API is available at `http://localhost:8000` and CORS permits the frontend origin `http://localhost:3000`.

## Frontend

In a second PowerShell window:

```powershell
cd frontend
Copy-Item .env.example .env
npm ci
npm run dev -- --host 0.0.0.0 --port 3000
```

Open `http://localhost:3000`. Set `VITE_USE_MOCK=true` in `.env` to use the localStorage mock instead of FastAPI; the default `.env.example` uses the real backend.

## Admin login

The default administrator password is `demo-admin`. Override it before starting the backend with `ADMIN_PASSWORD`. This default and the JSON profile store are intended for local demonstration and development only, not production deployment. Add real authentication, HTTPS, secret management, authorization, and a durable concurrent database before exposing the service to a network.

## Verification fixtures

The backend archive includes the healthy fitting, healthy calibration, healthy test, and faulty MAT fixtures under `samples/`. Adaptation stores bundles under `data/app/bundles/<motor>/<condition>.pth`, using the existing storage layout.

## Adaptation safety behavior

Adaptation progress reports only the phases the integration layer has actually reached. Cancelling a queued or running job marks it cancelled, and a worker that finishes after cancellation cannot publish a completed result over that state. The underlying verified ML functions remain unchanged.

Saving a reference never overwrites an existing motor-condition bundle by default. The API returns `BUNDLE_EXISTS`; the frontend then asks for an explicit replacement confirmation before retrying with `overwrite=true`.
