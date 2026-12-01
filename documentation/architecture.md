# Architecture

## Purpose and guiding principle

`dmdsim` is an interactive playground for Dynamic Mode Decomposition (DMD): it
generates synthetic modal line fields, decomposes them with flowTorch, and lets the
user explore and modify every DMD quantity visually — with the goal of building an
intuitive understanding of eigenvalues, mode shapes, amplitudes, phases, and the
reconstruction.

The guiding principle is a **GUI-independent core**: all math lives in
`dmdsim.signals` and `dmdsim.core` and operates on plain numpy arrays. The Bokeh
application (`dmdsim.app`) is a thin layer that calls the same functions a notebook
or CLI script would call. This keeps the GUI replaceable and the core testable.

## Layers

```
dmdsim/
├── signals/    synthetic data generation (numpy only)
│   └── generator.py   Mode + ModalSignal
├── core/       DMD engine wrapper, quantity container, field synthesis (numpy only)
│   ├── engine.py      fit_dmd() — the single entry point into flowTorch
│   ├── quantities.py  DMDResult — eigenvalues, modes, amplitudes, pairs
│   └── synth.py       synthesize() + mirror_conjugates() — the playground math
├── app/        Bokeh server application (thin layer)
│   ├── figures.py     figure/data-source builders (canvas-title-less; HTML headers via main.py)
│   └── main.py        DMDPlayground: widgets, callbacks, layout, entry points
└── tests/      pytest suite for the core (app layer intentionally untested)
```

Dependency direction: `app → core → signals` and `core/signals → flowTorch, numpy`.
Nothing in the core knows about Bokeh; nothing in `app` implements math.

## Data flow in the GUI

1. **Parameter change** (any widget in the "Signal" step changes):
   `DMDPlayground._on_parameter_change` → `_run_dmd()` (immediately when the
   auto-rerun toggle is active, otherwise only via the *Run DMD* button).
2. **`_run_dmd`**:
   `_build_signal()` reads the widgets and creates a `ModalSignal`
   → `fit_dmd(signal.samples, dt, rank)` (numpy → torch float64 → flowTorch DMD →
   numpy quantities; the engine symmetrizes the pair amplitudes so the
   conjugate-pair structure survives the numerics) → `_recompute_truth()` +
   `_recompute_fields()` cache the reconstruction AND the prediction
   (`synthesize_window` beyond the data window) plus the clean continuation
   of the signal.
3. **View updates** (`_update_*` methods): eigenvalue plane, spectrum,
   continuous-time eigenvalue plane, mode viewer, sliders/weight-grid bounds,
   time view, prediction views (original-vs-prediction forecast, error curve),
   status line, and readout are refilled from the new `DMDResult`; Bokeh pushes
   the patches to the browser.
4. **View-only interactions** (time slider, play animation, weight sliders,
   probe, prediction cursor, mode index slider) call the matching `_update_*`
   view methods only — **no refit**. The reconstruction and the prediction are
   read from the cached fields.

The layout is a `Tabs` widget with `tabs_location="left"` inside an application
bar (title + light/dark theme `Switch`); the tabs are ordered **Start** (default
landing tab: DMD in a nutshell, workflow navigation with Open buttons, tips),
**1 · Signal**, **2 · Eigenvalues**, **3 · Spectrum** (amplitude spectrum and
growth-direction plane — growth rate σ over phase velocity c = −2πf/κ — side
by side), **4 · Mode shapes**
(nested sub-tabs: Shape & propagation — TWO grouped subplots (quadratures
Re + Im + faded fitted-Im reference in one axes, and the traveling wave;
615×340 each, synced x-zoom, one constant y-ruler sized by the fit), the
wave animation with the direction arrow (length ∝ t·|c|, i.e. the net
propagation, hidden for standing waves) and the readout below, all live
under the morph slider — / Phase — / Space–time (heatmap of the selected
mode's contribution over x and t, time increasing upward: horizontal stripe
spacing = wavelength 2π/κ from the shape, vertical spacing = temporal period
1/f from the eigenvalue, stripe slope = propagation speed; diverging
blue-white-red color map with color bar)),
and **5 · Reconstruction** and **6 · Prediction**. All panels stay alive while
hidden, so widget state survives tab switching. Four time sliders and play
toggles (panels 1, 2, 4, 5) are two-way synchronized and drive one shared time
cursor; the prediction panel has its own independent cursor covering data plus
prediction horizon. Every panel carries a reset button: panel 1 restores the
default signal parameters (and refits), panels 2–6 restore the fitted DMD
values (weights and gains included).

**Editing loop (M3):** dragging an eigenvalue in the plane (PointDrawTool)
commits once per gesture; `_on_eigenvalue_drag` writes the new eigenvalues into
the result with conjugate mirroring (cached pair structure), recomputes
reconstruction and prediction via `_recompute_fields`, and refreshes spectrum,
λᵗ spiral, direction view, readout, and prediction views — the same feedback
path is used by the panel-5 weight sliders and the |b| gain spinner (effective
amplitude = fitted · weight · gain, pair-mirrored). Edits apply to the current
fit; a refit restores the fitted values, and the per-panel reset buttons
(`_reset_to_fit`) restore them on demand. Locked
drags (unit-circle lock) are temporary experiments and reset when another
eigenvalue is selected. The eigenvalue plane shades the two half planes to
mark the sign of Im λ (equivalently the frequency sign), and a small triangle
above each eigenvalue points in that wave's travel direction — computed from
the signed phase velocity c = −2πf/κ, so it flips live when the eigenvalue is
dragged across the real axis (a static half-plane direction label would be
wrong: both members of a conjugate pair travel the same way). The
propagation-direction readout states the link explicitly
(`Im λ` sign → side → travel direction via `c = −2πf/κ`), so dragging across
the real axis visibly flips the direction. The spectrum panel reinforces the
same link: its growth-direction plane plots each mode's growth rate σ over
the signed phase velocity c = −2πf/κ (above the zero line toward +x, below
toward −x), so a real-axis drag moves the mode's point across the zero line;
conjugate partners coincide there (one physical wave).

**Mode-shape morph (M4c):** the "standing ←→ traveling" slider edits the
selected mode's shape quadrature, `φ′ = Re(φ_fit) + i·t·Im(φ_fit)` (t = 1
fitted wave, t = 0 pure standing): the shape is then the exact superposition
(1±t)/2 of two opposite-traveling waves, so the readout reports the
traveling/standing split and the wave animation turns from traveling into an
in-place oscillation. The morph is written into `result.modes` (like all
edits), conj-mirrored to the partner, relative to the `_fit_modes` baseline,
and undone by the reset buttons; a re-sort bakes the current morph into the
new baseline (same semantics as the |b| scale).

## The playground math

The DMD reconstruction reads
`:math:`x(s,t) ≈ Re{ Σ_i φ_i(s) · b_i · λ_i^t }`` with mode shapes `φ_i`, complex
spectral coefficients `b_i`, and discrete eigenvalues `λ_i = exp((σ ± 2πif)·dt)`.
`core/synth.py:synthesize` implements exactly this; it is both the verification of a
fit (round trip) and the engine of the playground.

Editing semantics (used by the GUI and available in the core):

- **Eigenvalue radius** ↔ growth rate `σ = ln|λ| / dt` (unit circle = neutral).
- **Eigenvalue angle** ↔ frequency `f = arg(λ) / (2π·dt)`.
- Mode shapes `φ_i` and amplitudes `b_i` are kept from the fit; only `λ_i^t` (and
  optionally `b_i`) change.
- **Conjugate pairs**: real data produce pairs `(λ, λ̄)` with `(b, b̄)`, `(φ, φ̄)`;
  `mirror_conjugates(values, pairs, sources)` enforces this after an edit so the
  rebuilt field stays real-valued.

.. note:: Pair structure pitfall
    `DMDResult.pairs` is detected from the *current* values. Cache it right after a
    fit and reuse the cached list while editing; a recomputation after a manual
    edit would no longer see the pair that is being edited.

## Key design decisions

| Decision | Rationale |
|---|---|
| numpy at the engine boundary | `fit_dmd` converts numpy → torch float64 for flowTorch and returns numpy; the GUI and tests never see torch |
| float64 through the fit | flowTorch defaults to float32; the SVD/operator path preserves the input dtype, so float64 input gives double-precision eigenvalues |
| flowTorch as the only DMD engine | `core/engine.py` is the single wrapper; no DMD math anywhere else; variants can be added in one place |
| Generator produces spatial line fields | "1D" means one spatial dimension (traveling waves on a line), directly analogous to later 2D OpenFOAM fields; a scalar time series would make plain DMD rank-limited (≤ 1 mode) |
| Unit-norm mode shapes | flowTorch returns modes normalized to unit norm; amplitudes `|b|` scale accordingly (e.g., a constant field of 2.0 on 64 points gives \|b\| = 16) — documented to avoid confusion in the GUI |
| Absolute imports in `app/` | Bokeh's script/directory loader executes `main.py` outside the package context; relative imports would break under `bokeh serve` |
| Watchdog server shutdown | Bokeh's built-in session cleanup job never fires when the io loop is managed manually (Tornado 6.6 binds periodic jobs to `IOLoop.current()` at start time, not to the server's private loop); the app therefore runs its own watchdog that stops the server ~2 s after the last session disconnects |
| `Tabs(tabs_location="left")` + Start panel | the sidebar holds a Start landing tab (DMD in a nutshell + workflow navigation) followed by the numbered steps; panels stay alive while hidden |
| Pair colors across views | each conjugate eigenvalue pair shares one categorical color (`PAIR_PALETTE`, brighter `PAIR_PALETTE_DARK` in dark mode) so a physical mode is traceable across eigenvalue plane, λᵗ dynamics, spectrum, and reconstruction; unpaired modes are gray |
| In-place theming | light/dark themes are applied without rebuilding: figures/Divs are restyled from `THEMES` and the stored stylesheets' `css` strings are regenerated. `doc.clear()` is forbidden (it wipes session callbacks); a `GlobalInlineStyleSheet` is injected once, so theme switches **recreate and re-attach** the stylesheet objects. Widget surfaces live inside shadow DOM: they are themed via CSS custom properties on the model plus per-widget shadow-root stylesheets (buttons via the `--default*`/`--primary*` families, form-control text and sliders via `stylesheets`, slider fill via `bar_color`) — see `styling.py` |
| Layered explanations (M6) | every figure has an explainer block instead of caption text: an HTML header replaces the canvas title (technical title + one-line essence + CSS-only hover note), an always-visible "Try:" chip invites experiments, and a native `<details>` expander holds the encoding bullets and pro-tip background blocks. Copy is single-sourced across panels (shared cursor, pair colors, morph semantics each explained once); the Start panel shows the DMD pipeline as clickable stage buttons |
| Editing semantics | dragged eigenvalues and |b| scale edits apply to the current fit and are fed back to the reconstruction live; unit-circle-locked drags are temporary (reset on eigenvalue selection); a refit restores the fitted values |

## Roadmap position

See `PLAN.md` for milestones. M0 (setup), M1 (core), M2 (GUI), the GUI revise
phase (M2R), M3 (interactive eigenvalue editing), M4 (UX revision: start
panel, light/dark themes, beginner labels), the dark-mode revision (widget
shadow-DOM theming), and M6 (layered explanation redesign: explainer blocks
on every figure, clickable DMD pipeline on the Start panel) are done. Real
2D OpenFOAM data (M5) is deferred in the backlog; DMD variants and session
save/load are further backlog items.
