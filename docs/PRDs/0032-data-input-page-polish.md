# PRD 0032 — Data Input page polish

Status: Accepted · Date: 2026-12-16 · Grilled: 2026-12-16 · Source: A design review of the
Data Input page in both start points: it works, but its hierarchy is noisy and the empty,
first-launch state gives no direction.

This PRD also serves as the record of the decisions below. It changes the GUI adapter's
behaviour only: no engine, protocol, CLI or `form_model` behaviour changes. Decision 12 also
rewords user-facing text in the CLI help and the glossary.

---

## Problem Statement

The Data Input page is correct but harder to read than it needs to be:

- Every page sits in a box titled with the page name, so Data Input has three levels of
  borders and a title that repeats the highlighted sidebar button.
- On first launch the largest thing on the page is an empty table with column headers and a
  paragraph above it.
- In Common Parameters a value sits two columns away from its label, the readout's unit floats
  at the far right, and the synB0 checkbox breaks the label column.
- Remove Selected and Set Reverse PE Image are enabled with nothing selected; Clear All sits
  flush against routine actions.
- ID depth is a bare spinner whose effect is only explained in a tooltip.
- In fitted mode, a three-line paragraph runs ~150 characters wide, and the role grid — the
  part the user actually works in — is squeezed into a scroll area about four rows tall.
- Local staging, a WSL2/VM-only setting, takes a third of the Output section.
- Switching start point can draw two readiness-strip rows on top of each other for a frame.

## Solution

Quiet the page and point it at the next action: a plain page heading instead of a box, an
empty-state line inside each empty table, a label-value-option parameters grid, buttons that
are enabled only when they can act, a live Subject ID hint, a scrolling page that gives the
role grid its full height, and staging moved to Output Setup.

## Implementation Decisions

### App-wide

1. **Page heading, no page box.** The shared content `QGroupBox` that wraps every page is
   replaced by a plain heading: the page title in bold, about 4pt above the app font,
   left-aligned, no rule beneath and no border around the page. It applies to every page;
   a Data Input-only exception would make one page look unlike the rest.
2. **Readiness-strip rows are hidden before they are deleted**, so a rebuilt strip never
   shows the previous rows under the new ones.

### Data Input — raw start point

3. **Empty state inside the table.** The instruction paragraph above the subject table is
   removed. An empty table draws centred grey text in its viewport, gone at the first row:
   *"No subjects yet. Use Add Folder to add a folder of diffusion data: each run needs a .nii.gz
   image with matching .bvec and .bval files."* Text only — no second Add button.
4. **Button row:** `[Add Folder] [Remove Selected] [Set Reverse PE Image]  gap  [Clear All]
   … ID depth [n]`. Remove is enabled only with a selection; Set Reverse PE with a selection
   or when the list holds a single subject, which it then applies to (the existing lone-subject
   fallback); Clear All only with at least one row. A row's right-click menu offers Remove and Set Reverse PE
   Image.
5. **Subject ID hint.** A live line left of the ID-depth spinner, the raw twin of the fitted
   panel's "Subject ID: …" line. With subjects: *"Subject ID: last N folder name(s), e.g.
   sub-01"*, the example taken from the first row and updated as the depth changes. Empty:
   *"Subject ID: the last N folder name(s) of each run's path"*. The tooltip stays.
6. **Common Parameters grid:** label, value, then the option, the option still greying the
   value out.

   ```
   PE Direction:    [AP ▾]      ☑ Auto from JSON
   Readout Time:    [0.0500 s]  ☑ Auto from JSON/NIfTI
   RPE Scheme:      [none ▾]    No reverse PE (eddy correction only)
                    ☐ Use synB0-DISCO outputs instead of dwifslpreproc
   ```

   Readout time becomes a `QDoubleSpinBox` (suffix " s", 4 decimals, 0.0001–1.0 s). It still
   reaches `FormState.readout_raw` as text, so `form_model` and `is_readout_valid` are
   unchanged and remain the backstop. The synB0 description becomes the checkbox's own text.
   Labels stay Title Case, as everywhere else in the app.
7. **Output** stays a titled group holding only the Output Directory row.

### Data Input — fitted start point

8. **The paragraph is split by job.** The folder table's empty state reads *"No folders yet.
   Use Add Folder to add a subject's folder of DTI-fitting output, or a folder holding
   several."* One line stays above the role grid: *"Each file is matched by its name pattern;
   edit a pattern when your files are named differently."* The single-subject hand-pick note
   becomes the tooltip of the "File the run reads" header. "Every file is only read; results
   go to the output directory" is cut.
9. **The page scrolls, not the grid.** The whole Data Input page sits in one scroll area; the
   role grid's own scroll area goes, so the grid shows at full height. The fitted folder table
   has a fixed height of about five rows. The raw subject table keeps stretching — in raw mode
   it is the page's main content.
10. **Fitted folder table buttons:** Remove Selected is enabled only with a selection and is
    on the row's right-click menu. Re-check stays always enabled.

### Output Setup

11. **Local staging moves here**, as a "Local staging" group at the top of the page, above
    the output-retention groups, with its existing widgets and wording unchanged. Like before,
    it is hidden on the fitted start point. Staging is a rarely touched run-placement setting;
    the output directory, which readiness asks for, stays on Data Input.

### Vocabulary

12. **Diffusion, not DWI.** Every user-facing string — GUI text, CLI help, the glossary —
    says **diffusion data** (and **diffusion run** for one discovered acquisition) where it
    said DWI: users bring DTI and other diffusion acquisitions, and "DWI" reads to many as a
    three-direction scheme. MRtrix3 tool names (`dwifslpreproc`, `dwi2mask`, …), file names,
    code identifiers and comments are unchanged. The start-point row becomes
    `Run: [Full pipeline] [ROI only (fitted maps)]`, each option's tooltip saying where it
    starts and which stages run. The protocol and CLI token stays `start_from: raw|fitted`:
    it names the input, which is still accurate, and a rename would break protocol files for
    no gain.
13. **No trailing ellipsis on button and menu labels** ("Add Folder", not "Add Folder..."),
    app-wide. An ellipsis on in-progress text ("Starting…", "Cancelling…") stays: there it
    means the work is still going.

## Testing Decisions

The changes are widget arrangement and enable-state wiring in the adapter; `form_model` is
untouched, so its tests stand as they are. Each change is checked by rendering the window
offscreen in both start points (empty and with subjects) and by the existing test suite and
the Qt-guard test.

## Out of Scope

- Drag-and-drop of folders onto either table (considered, deferred).
- Sentence-case labels across the app.
- Any change to discovery, readiness rules, the protocol or the CLI.

## Rejected Alternatives

- **Flattening the box on Data Input only** — a special case in page switching that makes one
  page look unlike the others.
- **A second, large Add Folder button inside the empty table** — two buttons for one action.
- **Keeping "Start from:" with input names** (`[Raw diffusion data] [Fitted maps (ROI-only)]`)
  — the user is choosing how much of the pipeline runs, so the choice is named by that.
- **Renaming the `raw` protocol token** — it names the input, which is still accurate.
- **Keeping readout time as a text field with a unit label** — the spinbox rules out invalid
  input at no cost to the model, which still receives text.
- **Collapsing staging behind a disclosure on Data Input** — it would still crowd the page
  with a setting most users never touch.
