# DESIGN.md: E-NOSE SIGNAL LAB V2.1 (Glacier Cobalt & Emerald Edition)

## Design Read
Reading this as: **Precision Scientific Instrumentation Workstation** for ITS Instrumentation Engineering (`Sistem Pengolahan Sinyal`, Lecturer: Ahmad Radhy, S.Si., M.Si.), in a **Glacier Cobalt & Emerald** light architectural style. Dials: **ENERGY 2 / RHYTHM 2 / MOTION 1**.

## Three Dials
- **ENERGY = 2 (Crisp & High-Clarity)**: Cool Ice Porcelain canvas (`#F6F9FC`), pure white (`#FFFFFF`) Command Ribbon header anchored by a 3px Deep Cobalt (`#1D4ED8`) to Emerald Pine (`#047857`) signature rule, distinct interactive 4-stage DSP stepper bar, and clean high-contrast scientific cards.
- **RHYTHM = 2 (Stage-Driven Layout)**: Five-region desktop shell adapts to workflow stages: grouped architectural navigation rail, central 4-stage interactive Filter Lab (`1. Raw -> 2. Cleaned -> 3. Filtered -> 4. Processed`), split cleaning-delta & frequency-response plots, and dual-step Right Parameter & Signal Metrics Inspector.
- **MOTION = 1 (Restrained Engineering Feedback)**: Responsive hover/focus outlines, active stage highlighting, and live spinner only during async Python DSP execution.

## Centralized Glacier Cobalt & Emerald Color System (WCAG AA Verified via `contrast-check.py`)

### Primary Surfaces
- `BG_APP`: `#F6F9FC` (Ice Porcelain main workspace background)
- `BG_CARD`: `#FFFFFF` (Elevated plot cards, Command Ribbon header, and Navigation Rail)
- `BG_SECONDARY`: `#EFF4F9` (Right inspector dock, table alternating bands, and secondary containers)
- `BG_SIDEBAR`: `#FFFFFF` (Architectural grouped navigation rail with `#CBD5E1` border)
- `BG_SIDEBAR_HOVER`: `#EFF6FF` (Subtle cobalt wash hover fill)
- `BG_INPUT`: `#F8FAFC` (Crisp interactive control surface)

### Core Brand & Action Colors (2 Core Colors + 1 Deliberate Accent, R-29)
- **Core 1 (Deep Cobalt `#1D4ED8` / Sky Cobalt `#0369A1`)**: Navigation focus pill, active stage stepper, frequency spectrum trace, and cleaned-stage badge (`>= 5.93:1` on white; white text on `#1D4ED8` = `6.70:1` PASS).
- **Core 2 (Emerald Pine `#047857`)**: Primary filtered output trace, execute action fill, valid QA status badges (`5.48:1` white-on-emerald PASS; `5.48:1` emerald-on-white PASS).
- **Deliberate Accent (Signal Amber `#D97706` / trace `#EA580C`, text `#B45309`, Anomaly Crimson `#DC2626`)**: Reserved strictly for cleaning deltas, filter residuals, capability warnings, and detected `-5000` / `NaN` / spike markers.

### Text & Borders
- `TEXT_PRIMARY`: `#0F172A` (`> 16.5:1` on `#FFFFFF` and `#F6F9FC`)
- `TEXT_SECONDARY`: `#334155` (`> 9.5:1` on `#FFFFFF` and `#F6F9FC`)
- `TEXT_MUTED`: `#526277` (`> 5.4:1` on `#FFFFFF` and `#F6F9FC`)
- `TEXT_DISABLED`: `#94A3B8` (disabled hints only)
- `BORDER_PANEL`: `#CBD5E1`, `DIVIDER`: `#E2E8F0`, `BORDER_INPUT`: `#64748B` (`>= 4.5:1` control boundary)

### Scientific Trace Semantics (Explicit 4-Stage Observability)
- Stage 1 Raw Signal (`x_raw`): `#94A3B8` (`1.35px` solid Slate Mist)
- Stage 2 Cleaned Signal (`x_cleaned`): `#0284C7` (`1.95px` Sky Cobalt)
- Stage 3 Filtered Signal (`y_filtered`): `#047857` (`2.35px` solid Emerald Pine)
- Stage 1->2 Cleaning Delta (`x_raw - x_cleaned`): `#D97706` (Amber)
- Stage 2->3 Filter Residual (`x_cleaned - y_filtered`): `#EA580C` (Signal Orange)
- Frequency Spectrum (`|X(f)|`): `#1D4ED8` (Deep Cobalt)
- LTI Frequency Response (`|H(f)|`): `#6D28D9` (Violet)
- Invalid / Detected Spikes (`-5000`, `NaN`, MAD spikes): `#DC2626` (Crimson markers)

## Purpose Justification Log (R-31)
1. **White Command Ribbon + 3px Cobalt-Emerald Accent Rule**: Replaces full-width blue-cyan banners with crisp high-legibility laboratory header chrome and instant visual separation from cloned templates.
2. **Interactive 4-Stage Pipeline Stepper (`Raw -> Cleaned -> Filtered -> Process`)**: Directly visualizes the lecturer-required signal processing sequence (`clean before filter before transform`) and lets users isolate or overlay any stage in one click.
3. **Architectural Grouped Sidebar with Live Instrument Telemetry Footer**: Organizes 14 modules by operational workflow stage and displays live active dataset sampling/axis facts in the lower rail instead of decorative waves.
4. **Dual-Step Right Inspector (`Step 1 Cleaning` + `Step 2 Filtering` + `Metrics Audit`)**: Separates invalid/spike repair (`Raw -> Cleaned`) cleanly from frequency/polynomial filtering (`Cleaned -> Filtered`) with side-by-side numeric delta verification.
5. **Component Radius Hierarchy (`10px` cards, `8px` buttons/stepper, `6px` inputs)**: Tight geometric precision aligned with scientific laboratory instruments.
