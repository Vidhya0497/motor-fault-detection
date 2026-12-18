# Architecture & design

## Selected direction
- **Industrial signal desk** (0.82): a calm, high-contrast operations workspace with a persistent navigation rail and evidence-first cards.
- **Clinical instrument panel** (0.06): a more clinical, white-on-white diagnostic interface with dense readouts.
- **Field notebook** (0.04): a warmer, annotation-led monitoring experience with larger notes and softer dividers.

## Design movement
Industrial signal desk: restrained enterprise SaaS inspired by instrumentation consoles, with soft surfaces and strong semantic states.

## Core principles
1. Make the state of each motor legible in one glance.
2. Put evidence (score, threshold, quality) beside decisions.
3. Keep the operator’s next action obvious and reversible.
4. Use semantic color only for safety-relevant states.

## Color philosophy
Deep teal-blue gives the tool an engineered, reliable anchor. Light grey canvas and white cards reduce visual fatigue during long monitoring sessions. Green, red, and amber are reserved for healthy, fault, and attention states with dark text for WCAG AA readability.

## Layout paradigm
A persistent left command rail paired with a wide working canvas. Dense tables scroll inside their own containers rather than forcing the whole page to scroll horizontally.

## Signature elements
- A teal vertical rail marker for the active page.
- Compact uppercase eyebrow labels for dataset and reference context.
- Evidence strips that pair metric, threshold, and interpretation.

## Interaction philosophy
Actions are explicit, mock states are labelled, and destructive actions use a confirmation dialog. Uploads preserve the original file objects and show their metadata without reading or transforming them.

## Animation
Use short 160ms opacity/translate transitions for cards and drawers; keep state transitions calm and avoid decorative motion. Progress bars may animate linearly only while work is running.

## Typography system
Inter throughout. Page titles use 28px/34px semibold, section headings 16px/24px semibold, body copy 14px/21px, and compact labels 11px/16px semibold with letter spacing.

## Brand essence
A practical bearing-monitoring control room for teams that need trustworthy, motor-specific decisions. Personality: measured, precise, reassuring.

## Brand voice
Headlines are direct and evidence-led. CTAs describe the next operation.
- “Review the signal before you save the result.”
- “Build a reference from healthy recordings.”

## Wordmark & logo
A monogram mark made from three vertical signal bars enclosed by a thin bracket, paired with the name “Motor Fault Detection”. The mark is represented in the interface by the signal-bar icon and not by a generic text treatment.

## Signature brand color
Teal-blue #1F6F8B.

## Core architecture
- `src/api/client.ts` is the only API surface imported by pages.
- `src/api/mock.ts` contains clearly named demo implementations and state.
- `src/api/http.ts` contains typed REST implementations matching `API_CONTRACT.md`.
- `src/types.ts` owns all request and response types.
- React Router owns route protection and page navigation.
- TanStack Query owns read caching and mutation invalidation.
- Recharts renders backend-provided scores and validation values only; no ML calculations are performed in the frontend.
