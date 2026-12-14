# PRD 0026 — Anisotropic preview voxel size

Status: Accepted · Date: 2026-12-13 · Grilled: 2026-12-13 · Source: A feature request to let
the ROI Placement tab's shape preview take a non-isotropic voxel size. **Amends** PRD 0025,
Decision 19, which rejected "separate in-plane / slice-thickness values". That rejection is
now reversed.

This PRD also serves as the ADR of record for the decisions below.

---

## Problem Statement

The shape preview draws the editor's draft shape on a grid of one isotropic voxel size,
1.0–3.0 mm. Most of the user's scans are not isotropic: in-plane sides often differ
slightly (e.g. 1.8 × 2.0 mm), and clinical DTI slices are often 3–5 mm thick. A sphere's
voxel total depends on the slice thickness, so on an isotropic preview the total can be
wrong for the user's real data. A 3.0 mm ceiling also cannot express a thick slice at all.

## Solution

The **preview voxel size** becomes three independent values, X / Y / Z, in one row:
`Preview voxel size (mm):  X [2.0]  Y [2.0]  Z [2.0]`.

- X (left–right) and Y (anterior–posterior) are in-plane. The canvas draws voxels and the
  grid at their true size, so a voxel is a rectangle when X ≠ Y.
- Z is through-plane. It is not drawn; it shows only in the voxel total of the caption,
  which keeps the form `N voxels (M in this slice)`. A square stays on one slice, so Z
  never changes its count.

## Implementation Decisions

1. **Three independent fields, no lock.** *Rejected:* two fields (in-plane + slice
   thickness), which cannot express unequal in-plane sides; and an "X = Y" lock, which
   adds a control for little gain.
2. **Ranges.** X and Y keep 1.0–3.0 mm; Z widens to 1.0–6.0 mm, to cover thick clinical
   slices. All three step by 0.1 mm and default to 2.0 mm, so the preview starts
   isotropic and matches its old behaviour.
3. **Caption unchanged.** The total already counts the 3D mask. *Rejected:* adding a
   slice-span count ("…, 3 slices"), which was not asked for.
4. **Still a preview aid.** Entered by hand, not in `FormState`, not persisted, never sent
   to the engine. Reading it from a loaded subject's header stays out of scope (PRD 0025).
5. **The model takes an (x, y, z) triple.** `build_shape_preview` sizes its synthetic grid
   per axis and still builds the mask with the engine's `create_shape_mask`, so the preview
   cannot show a voxel the engine would not produce (PRD 0025, Decision 21).

## Testing Decisions

At the existing Qt-free seam, `build_shape_preview` (`test_shape_preview_model.py`):

- Thinner slices raise a sphere's total but not its in-slice count (worked example:
  2.5 mm radius on 2 × 2 × 1 mm is 17 voxels, 5 in the slice).
- Slice thickness never changes a square's count.
- Unequal in-plane sides land differently on each axis.
- Counts agree with an independent engine mask on anisotropic grids.
- The per-axis ranges and defaults.

## Out of Scope

- Reading the voxel size from loaded data.
- Coronal or sagittal views of the Z extent.
- Widget-level tests.
