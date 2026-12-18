# Product requirements

Motor Fault Detection is a frontend-only condition-monitoring dashboard for industrial motor bearings. An existing Python ML system is the source of truth; the frontend displays backend results and must not calculate scores, thresholds, or statuses.

## Roles and routes
- Mock login supports Create account and Sign in for User and Admin roles.
- User routes: Overview, Run Detection, History, History Detail, Motor Detail, Profile, Settings.
- Admin routes: Motors, Adaptation, Validation, System Info.
- A User opening an admin URL sees a no-access state.

## API boundary
All backend calls are typed async functions in `src/api/client.ts`, selected between mock and HTTP implementations by `VITE_USE_MOCK`. Pages never call fetch or use mock data directly. Profile, motor-detail, history-detail/delete, and adaptation-cancel functions are included.

## Mock state
The initial mock state is empty and all user-created data is stored under versioned key `mfd-demo-store-v2`: profile, preferences, activity, motors, references, adaptation jobs/results, and history. Validation rows and System Info values remain static reported project results. Admins can reset the store.

## Product behaviors
- Profile editing, avatar colours, password demo validation, preferences, activity, dropdown, sign out, and refresh persistence.
- Detection supports linked motor/condition selection, drag/drop and browse, removal, disabled states, mismatch warnings, `bad.mat` rejection, progress, results, chart, save, and reset.
- History supports combined filters, sorting, pagination, CSV export, detail charts, and confirmed deletion.
- Admin Motors supports add/edit/delete, unique IDs, search, reference links, and motor detail.
- Adaptation supports both upload groups, duplicate blocking, rejected files, animated job states, cancellation, discard, result chart, and reference save.
- Validation supports details rows, chart switching, and CSV export. System Info supports version copying and reset.

## Quality
Use a light industrial SaaS visual system with visible focus rings, labelled inputs, keyboard-friendly buttons, semantic status colors, empty/loading/error states, and tablet-safe tables. No ML logic is added.
