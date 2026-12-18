# Motor Fault Detection

Frontend-only React + TypeScript + Vite dashboard for an industrial motor-bearing condition-monitoring workflow. The interface uses mock data by default and is designed to connect to an existing FastAPI service later. It does not implement machine learning, read `.mat` files, or calculate scores, thresholds, or statuses.

## Run locally

```bash
npm install
npm run dev
npm run build
```

The Vite dev server runs on port 3000.

## Structure

- `src/App.tsx` — routes, shell, profile/settings, detection, history, motor, adaptation, validation, and system views.
- `src/types.ts` — shared domain and API types.
- `src/api/client.ts` — typed facade used by pages.
- `src/api/mock.ts` — empty-state-first mock implementation and versioned persistence.
- `src/api/http.ts` — typed REST adapter for the future FastAPI service.
- `API_CONTRACT.md` — endpoint contracts.
- `public/manus-routes.json` — managed-preview route manifest.

## Mock mode and persistence

Mock mode is selected by `VITE_USE_MOCK` and defaults to true. It keeps the `Demo data` badge visible and stores all user-created profile, preferences, activity, motors, references, adaptation state, and history under `mfd-demo-store-v2`. A fresh store contains no users, motors, references, detections, or seeded operational data. The Admin System Info page can reset all demo data and reload the app.

```env
VITE_USE_MOCK=false
VITE_API_URL=http://localhost:8000
```

## Workflow notes

Create an account or sign in with name, email, and role. Admin accounts use the demo password `demo-admin`. Admins can add a motor, upload at least two `.mat` files in each adaptation group, run the reference job, and save the resulting reference. Users can then upload a recording and save detection results to History. A file named `bad.mat` is rejected; filenames containing `mismatch` or `N15_M07_F10_KA03_4` show the amber condition warning. The frontend keeps files unchanged and sends them to the API boundary.

Validation and System Info contain only reported project results, not sample operational data. User roles are blocked from administration routes. Controls without a real action were removed, including the former decorative notification bell and workspace switcher action.
