# PRD 0025 — User-sized ROI shapes and an in-tab shape preview

Status: Accepted · Date: 2026-12-13 · Grilled: 2026-12-13 · Source: A feature request to
replace the fixed ROI shape choices on the ROI Placement tab with user-sized shapes and a
preview. **Supersedes** PRD 0015's closed ROI shape catalog (`ROI_SHAPES` is retired) and
**amends** PRD 0016 (the default sphere, and with it the bare `rois` token, moves from
3.0 mm to 2.5 mm radius).

This PRD also serves as the ADR of record for the decisions below. Each numbered
Implementation Decision states the choice, the alternative that was rejected, and why.

> **Process note.** Taken through a grilling session (2026-12-13, 29 questions over four
> rounds). A brief literature sweep of DTI-ALPS ROI conventions (12 sources) informed the
> ranges, the default sphere, the preview voxel size and the fibre schematic; its findings
> are summarised under Further Notes. Two of its findings were weighed and deliberately
> **not** followed (Decisions 2 and 12); both are recorded with their reasons.

---

## Problem Statement

The ROI Placement tab offers five fixed shapes as checkboxes: Sphere 2.0 / 2.5 / 3.0 mm,
Square 2x2 and Square 3x3. The user cannot ask for any other size without the CLI (spheres
only, 1.0–4.0 mm) or editing source. The squares are voxel-count shapes with no physical
size, so the same "Square 3x3" is a different region on 2 mm and 2.5 mm data.

The user also has no way to see what a shape will look like against the fibre bands it is
meant to sit in, or how the Adaptive method's drift constraint relates to the shape's
size, before committing to a run.

## Solution

**Shapes become user-sized.** An ROI shape is a *kind* plus a *size in millimetres*:

- **Sphere** — radius 1.0–6.0 mm.
- **Square** — side length 2.0–10.0 mm, on a single axial slice.

Both are generated from the centroid by the same rule: a voxel belongs to the mask when
its centre is within the shape, boundary inclusive. `squarev4`, `squarev9` and the
V1-optimized corner selection are removed.

**The ROI Placement tab becomes an editor, a preview and a list.** The user picks a kind
and a size in an editor row, sees it drawn live over a to-scale schematic of the
projection and association fibre bands, and clicks **Add** to put it in the **ROI shapes
list**. That list is what the run loops over. Shapes can be added and removed freely
before a run.

**The CLI follows.** `run` and `reanalyze` take `--sphere R[,R…]` and `--square L[,L…]`
over the same ranges.

## User Stories

1. As a DTI researcher, I want to enter any sphere radius from 1.0 to 6.0 mm, so that I
   can match the ROI size of the study I am replicating.
2. As a DTI researcher, I want to enter a square side length in millimetres, so that the
   shape I ask for means the same thing across datasets with different voxel sizes.
3. As a DTI researcher, I want to see my shape drawn over the projection and association
   fibre bands before I run, so that I can judge whether it fits inside a band.
4. As a DTI researcher, I want the preview to show which voxels the mask would include
   and how many, so that I am not misled about how a millimetre size lands on a voxel
   grid.
5. As a DTI researcher, I want to change the preview's voxel size, so that I can see how
   my shape lands on my own acquisition.
6. As a DTI researcher, I want the preview to show how far the association ROI may drift
   in Y under the Adaptive method, so that I can relate the drift setting to the shape
   size.
7. As a DTI researcher, I want the drift overlay hidden when the method is Standard, so
   that the preview does not show a constraint that will not be applied.
8. As a DTI researcher, I want to add several shapes to a visible list, so that one run
   compares them.
9. As a DTI researcher, I want to remove a shape from the list, so that I can correct a
   mistake before running.
10. As a DTI researcher, I want clicking a shape in the list to show it in the preview,
    so that I can re-inspect anything I have queued.
11. As a DTI researcher, I want **Add** disabled when the shape is already in the list,
    so that I cannot queue the same analysis twice.
12. As a DTI researcher, I want the list to start with the literature-standard 2.5 mm
    radius sphere, so that an untouched form runs the conventional analysis.
13. As a DTI researcher, I want Run blocked with a reason when the list is empty, so that
    I am not surprised by a shape I did not ask for.
14. As a DTI researcher, I want results processed and written in the order I added the
    shapes, so that the output order is predictable.
15. As a CLI user, I want `--square L[,L…]`, so that I can run and reanalyze with
    millimetre squares from scripts.
16. As a CLI user, I want out-of-range sizes rejected up front, so that a typo does not
    produce a degenerate ROI.
17. As a user loading a saved config, I want a clear error naming the entry when it
    contains a retired shape or an out-of-range size, so that I know what to fix.
18. As a maintainer, I want the size ranges defined once, so that the GUI, the CLI and
    the engine cannot disagree.
19. As a maintainer, I want the preview to compute its voxels with the engine's own mask
    builders, so that the preview cannot show something the engine would not produce.
20. As a maintainer, I want the preview's logic testable without Qt, so that it follows
    the `form_model` / `viewer_model` pattern.

## Implementation Decisions

### Shape geometry (engine)

1. **A shape is `(kind, size_mm)`.** The geometry dict carried in
   `BatchConfig.roi_shapes` is `{"type": "sphere", "radius": r}` or
   `{"type": "square", "length": L}`. *Rejected:* keeping voxel-count squares beside
   millimetre spheres — two units for one concept, and the square would stay
   acquisition-dependent.

2. **Square rule: millimetre distance on voxel centres, inclusive.** A voxel is in the
   mask when `|Δx| ≤ L/2` and `|Δy| ≤ L/2` in mm from the centroid voxel, at the
   centroid's Z slice. This mirrors `create_sphere_mask`'s `dist² ≤ r²`, so both shapes
   share one boundary convention and honour anisotropic voxels.
   *Consequence, accepted:* blocks are always odd-sized and centred. On 2 mm voxels,
   2.0–3.5 mm is 1 voxel, 4.0–7.5 mm is 3×3, 8.0–10.0 mm is 5×5. **A 2×2 block is not
   expressible**, and a "4.0 mm" square is 6 mm across.
   *Rejected:* a count rule (`n = round(L / voxel)`, even `n` offset from the centroid).
   It would reproduce the 2×2 square that Georgiopoulos 2024 uses and Ulloa 2025
   recommends for cross-study comparability, but an even block has no centre voxel, so
   "generate the shape from the centroid" stops being true. *Also rejected:* an exclusive
   boundary (`<`), which would make the square disagree with the sphere.

3. **The square is single-slice.** *Rejected:* a cube. The single axial slice is the
   established ALPS square convention; the sphere covers the 3D case.

4. **`squarev4`, `squarev9` and V1-optimized corner selection are removed everywhere** —
   mask builders, adaptive search branches, CLI flags, viewer display names, glossary.
   With the square always centred there is no corner to choose, and the square no longer
   needs V1 data to be built. *Rejected:* keeping the old tokens readable in the viewer.
   This is a pre-release clean break, consistent with the Refine→Adaptive rename: result
   folders written with `rois_squarev4/` or `rois_squarev9/` become unreadable.

5. **Ranges live once, in `processing/constants.py`.** Sphere radius 1.0–6.0 mm
   (replacing `ROI_SPHERE_RADIUS_RANGE = (1.0, 4.0)`), square length 2.0–10.0 mm. The GUI
   spin boxes, the CLI validators and the config-file validation all read them. The GUI
   step is 0.5 mm with one decimal place. The square minimum is one typical voxel; its
   maximum admits the largest squares in the literature (about 9.4 mm).

6. **Adaptive search is unchanged apart from the mask builder.** Same window, same
   scoring, same drift constraint.

### On-disk contract

7. **Tokens.** `shape_token` remains the single geometry → token function. Spheres stay
   `sphere{r}`; squares become `square{L}` with the same number formatting
   (`4.5 → square4p5`, `6.0 → square6`). The viewer's `roi_display_name` renders them as
   `Sphere 2.5mm` and `Square 6.0mm`, with the ` (a)` suffix for adaptive as today.

8. **The default sphere is 2.5 mm radius (amends PRD 0016).** `DEFAULT_SPHERE_RADIUS`
   moves from 3.0 to 2.5 and the default collapse moves with it: bare `rois/` and
   `alps_results.csv` now mean the 2.5 mm sphere, and a 3.0 mm sphere writes
   `rois_sphere3/`. 2.5 mm radius (5 mm diameter) is the most common ROI in the
   literature. *Rejected:* leaving the collapse at 3.0 while the GUI default is 2.5 —
   `rois/` would no longer mean "the default". *Accepted cost:* an existing `rois/`
   folder is displayed as 2.5 mm although it holds 3.0 mm results.

9. **Different sizes may produce identical masks, and that is not detected.** Square 4.5
   and Square 7.0 yield the same 3×3 mask on 2 mm data but write separate folders and
   CSVs. The token records what the user asked for; the real voxel size is only known
   per subject at run time.

### CLI

10. **`run` and `reanalyze`** replace `--squarev9` / `--squarev4` with
    `--square L[,L…]`, and `--sphere` widens to 6.0 mm. Both are validated against the
    shared ranges. With no shape flags, the default 2.5 mm sphere runs.

### GUI — the ROI shapes list (supersedes PRD 0015)

11. **The ROI shape catalog is retired.** `ROI_SHAPES` / `RoiShape` in `gui/config.py`
    and `FormState.roi_shape_flags` are replaced by an ordered list of shapes in
    `FormState`, which `build_batch_state` maps to geometry dicts. The closed
    input-selection vocabulary PRD 0015 described no longer exists; input and on-disk
    vocabularies are now both open.

12. **Editor row.** A Sphere/Square choice, one size spin box labelled `Radius (mm)` or
    `Length (mm)` according to the kind, and an **Add** button. The square starts at
    6.0 mm (3×3 and genuinely 6 mm across on 2 mm voxels). *Rejected:* also showing the
    sphere's diameter. The sweep found radius/diameter confusion in published tooling,
    but the label alone was judged sufficient.

13. **List behaviour.**
    - Starts with Sphere 2.5 mm.
    - Rows can be added and removed freely; no cap.
    - Insertion order is the processing and CSV order.
    - **Add** is disabled while the editor's draft is already in the list.
    - Clicking a row loads it into the editor (and so into the preview). There is no
      in-place edit: to change a row, remove it and add again.

14. **An empty list blocks Run** with "Add at least one ROI shape", through
    `compute_readiness` and the matching pre-flight validation. *Rejected:* the old
    silent fallback to the default shape, which suited checkboxes but would surprise a
    user who deliberately emptied a list. The "nothing selected" fallback in
    `form_model` is removed.

15. **Saved configs.** Loading replaces the list. A `roi_shapes` entry with a retired
    type or an out-of-range size fails with a validation error naming the entry; there
    is no migration. Duplicate entries collapse to the first occurrence.

16. **Layout.** Two columns: parameters, editor row, list and the Adaptive Search Range
    group on the left; the preview on the right. The static "ROI Placement Process" text
    box is removed. *Rejected:* a separate preview window — embedded, the preview sits
    beside the spin boxes that drive it and needs no inputs of its own.

### GUI — the shape preview

17. **What it draws.** A top-down axial schematic of one hemisphere: projection band on
    the left, association band on the right, the editor's draft shape drawn on both, each
    centred on a voxel at the band's centre.
    - The ideal outline (circle or square) over a faint voxel grid, with the voxels the
      mask includes highlighted.
    - A sphere is shown as its centroid-slice cross-section; the highlighted voxels are
      that slice's.
    - A caption with the voxel count (for a sphere, the total and the in-slice count) and
      the hint "sizes are snapped to whole voxels".
    - A millimetre scale bar and the note "schematic, not subject anatomy".

18. **Fibre schematic constants.** Each band 10 mm wide, 2 mm gap, centres 12 mm apart.
    The 12 mm spacing is what every template ROI definition found uses. The width is a
    judgement: narrower than the JHU atlas labels (11–12 mm, an upper bound) and
    consistent with a one-voxel gap between ROIs. These are schematic values and live
    beside the preview model, not in the engine.

19. **Preview voxel size.** One isotropic spin box, 1.0–3.0 mm in 0.1 steps, default
    2.0 mm. It is a preview aid only: not persisted, never sent to the engine.
    *Rejected:* reading it from the first loaded subject (possible follow-up), and
    separate in-plane / slice-thickness values.
    **Amended by PRD 0026:** the voxel size is now three independent X / Y / Z values
    (Z up to 6.0 mm); the "separate values" rejection is reversed.

20. **Drift.** The preview reads the tab's existing Assoc Y Drift and Assoc Z Drift spin
    boxes. Y drift is drawn as dashed ghost outlines of the association ROI at ±N voxels
    along Y. Z drift is through-plane, so it is a caption ("Z drift: ±N slices, not
    visible in axial view"). Both are hidden when the ROI method is Standard.

21. **The preview model is Qt-free and calls the engine's mask builders.** A pure model
    in `gui/` takes kind, size, voxel size, drift and method, builds the mask with
    `create_sphere_mask` / the new square builder on a small synthetic grid, and returns
    plain data (outline geometry, included voxels, counts, ghost offsets, captions). The
    widget only paints. *Rejected:* drawing-side geometry of its own, which could
    disagree with the engine.

### Delivery

22. **One branch, two commits.** (1) Engine, CLI, tokens and the default move — testable
    without the GUI. (2) The GUI list, editor and preview. `CONTEXT.md` is updated with
    each.

## Testing Decisions

Tests assert external behaviour at the highest existing seam; no new seams are needed.

- **Square mask builder** (`test_roi_placement.py`): voxel counts at the boundaries of
  the inclusive rule (2.0, 3.5, 4.0, 7.5, 8.0 mm on 2 mm voxels), anisotropic voxels,
  single-slice extent, centred on the centroid.
- **Tokens** (`test_results_layout.py`): `square{L}` formatting, the default collapse at
  2.5 mm, a 3.0 mm sphere no longer collapsing, and retired tokens no longer parsed.
- **Ranges**: CLI validators accept and reject at the bounds for both flags; config
  loading rejects a retired type and an out-of-range size with the entry named.
- **Form model** (`test_form_model.py`): the shape list maps to geometry dicts in order;
  an empty list makes `compute_readiness` report the blocking reason.
- **Preview model** (new, Qt-free): voxel counts agree with the engine builders for the
  same inputs; ghost outlines appear only for Adaptive/Both and scale with the voxel
  size.
- **Regression touch-up**: tests pinning `squarev4` / `squarev9`, the V1 corner
  tie-break, or the 3.0 mm default are removed or updated.

## Out of Scope

- **Coronal or sagittal preview views.** Axial only for now; Z drift stays a caption.
- **Even-sized (2×2) squares** — see Decision 2.
- **Reading the preview voxel size from loaded data.**
- **Detecting list entries that produce identical masks.**
- **Migrating old configs or old result folders.**
- **A GUI reanalysis screen.** Reanalysis remains CLI-only.
- **Widget-level tests** — the Qt-free models are the tested surface.

## Further Notes

**Literature sweep (2026-12-13), in brief.**

- The most common ROI is a 5 mm *diameter* sphere, i.e. 2.5 mm radius (Yokota 2019,
  Kamagata 2022, Tatekawa 2023, Liu 2023, Qiu 2025; Taoka 2017 as a 5 mm circle, known
  here only through Taoka's 2024 review).
- The largest fixed ROIs are about 9.4 mm across (Taoka 2022, CHAMONIX), which also found
  larger ROIs more reproducible and shape much less important than size.
- Squares in use are 2×2 and 3×3 voxels on one slice at 2 mm voxels (Georgiopoulos 2024;
  Ulloa 2025).
- 2 mm isotropic is the typical voxel size.
- Template ROI centres for projection and association fibres are 12 mm apart in every
  definition found (Liu 2023 / gbarisano, Qiu 2025, Zhang 2021). No paper reports a
  measured band width; the 11–12 mm figure is a measurement of the JHU-ICBM label atlas
  made during the sweep.
- The gbarisano pipeline shipped with a 5 mm *radius* while its paper stated a 5 mm
  diameter, corrected in 2025 — the reason every size in this tool is labelled with its
  unit and meaning.

**Glossary changes to make in `CONTEXT.md`.** Retire *ROI shape catalog* and
*V1-optimized corner selection*; redefine *ROI type / token* and *Geometry → token* for
`square{L}` and the 2.5 mm default; add *ROI shapes list* and *Shape preview model*.
