# PRD 0027 — Advanced processing sidebar

Status: Accepted · Date: 2026-12-13 · Grilled: 2026-12-13 · Source: A request to restructure
the GUI so users focus on what they must attend to (data input, ROI placement, results), with
the per-tool pages most users never change moved into an "advanced settings" section.

This PRD also serves as the ADR of record for the decisions below.

---

## Problem Statement

The GUI sidebar lists nine numbered **Pipeline Stages** (ten in synB0 mode): Data Input,
dwidenoise, mrdegibbs, dwifslpreproc, dwi2tensor, tensor2metric, Registration, ROI
Placement, Results. The numbering implies a sequence the user must walk, but only three of
those entries need attention from almost every user. The tool pages (dwidenoise through
Registration) are left at their defaults by nearly everyone; only advanced users add flags.
The list also mixes engine processing steps with an input form and a results summary, so
"stage" means two different things.

## Solution

A GUI-only navigation change, plus naming stages instead of numbering them everywhere. The sidebar drops the stage numbers and becomes:

```
Console
─ Setup ─
  Data Input
  synB0-DISCO        (synB0 mode only)
  ROI Placement
  Output Setup
─ Results ─
  Batch Results
  Results Viewing
  Quality Report
─ ▸ Advanced processing ─   (collapsed)
  dwidenoise
  mrdegibbs
  dwifslpreproc      (Eddy in synB0 mode)
  dwi2tensor
  tensor2metric
  Registration
```

Every page keeps its current contents, defaults and meaning; only where it is reached from
changes.

## Implementation Decisions

1. **Navigation only.** The protocol, its hash, and the behaviour of the engine and the CLI are untouched. Every
   option keeps its default and meaning. *Rejected:* changing defaults or dropping options
   as part of the same change.
2. **A collapsible sidebar group, pages reused unchanged.** *Rejected:* one tabbed
   "Advanced settings" page (requires rebuilding the pages) and a separate dialog (splits
   the form across windows, against the single form model).
3. **Membership of Advanced processing:** dwidenoise, mrdegibbs, dwifslpreproc (Eddy in
   synB0 mode), dwi2tensor, tensor2metric, Registration, in engine run order. The
   "Enable … (recommended)" toggles on dwidenoise and mrdegibbs move with their pages.
   synB0-DISCO and Output Setup stay out of Advanced: synB0-DISCO because a user who turns
   synB0 mode on must supply its output directory, Output Setup by choice.
4. **"Stage" means an engine processing step; sidebar entries are pages** (see
   `CONTEXT.md`, *Stages and pages*). No numbers in the sidebar, and no "Stage N:" in page
   titles. The "Pipeline Stages" header goes.
5. **The Stage 9 "Results" page becomes "Batch Results"** in the Results group. It still
   renders the batch results summary (title, per-subject ALPS table, saved-to footer,
   View Results / Open Output Folder), and the app still switches to it when a batch
   finishes. Its pre-run placeholder becomes one line saying no batch has run in this
   session; its standalone "View Results" button goes, as Results Viewing does that job.
   *Rejected:* drawing the summary above the docked viewer (squeezes it) or on the Console
   (mixes progress and results).
6. **Collapse behaviour.** Advanced processing starts collapsed on every launch; its state
   is not persisted. Once expanded it stays open for the session. Navigating to an
   advanced page expands the group so the selected entry is visible.
7. **The synB0 toggle** still rebuilds only the mode-dependent entries: synB0-DISCO in
   Setup, dwifslpreproc ↔ Eddy in Advanced processing.
8. **Startup page is Data Input.**
9. **Stages are named, never numbered, anywhere in the codebase.** Every "Stage N"
   comment, docstring and help string is replaced by the stage's name: in
   `processing/state.py` (which used the old GUI numbering, inconsistently),
   `processing/pipeline.py` (whose numbers matched the engine), `processing/commands.py`,
   `tests/test_preflight.py`, `gui/app.py`, and the `--no-denoise` / `--no-degibbs` help in
   `cli/run.py`. The help text change is cosmetic, so Decision 1 still holds. *Rejected:*
   keeping numbers where they happen to be correct; numbers go stale when stages change,
   names do not.

## Testing Decisions

Behaviour changes live in the Qt adapter (`gui/app.py`) and the stage list in
`gui/config.py`; elsewhere only comments, docstrings and help text change.
Existing presentation-model and engine tests must pass unchanged, which is the check that
the protocol was not touched. Readiness-strip targets (`NAV_DATA_INPUT`, `NAV_SYNB0`,
`NAV_ROI`, `NAV_OUTPUT_SETUP`) must still route to their pages. Verified by launching the
GUI in both modes.

## Out of Scope

- Marking pages whose settings differ from the defaults (considered; deferred).
- Persisting any advanced setting or the collapse state across launches.
- Widget-level tests.
