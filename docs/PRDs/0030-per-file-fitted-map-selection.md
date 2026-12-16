# PRD 0030 — Per-file fitted-input selection

Status: Accepted · Date: 2026-12-16 · Grilled: 2026-12-16 · Source: A request for finer file
selection on Data Input's "Fitted maps (ROI-only)" start point, for users whose fitted files
are spread across directories or named differently from the pipeline. Spec: issue #67.

This PRD also serves as the ADR of record for the decisions below. It amends PRD 0028.

---

## Problem Statement

PRD 0028 has an ROI-only run read one fitted-maps folder, found by the pipeline's own fixed
suffixes. Users who fitted elsewhere rarely match that: their files sit in several
directories, or are named another way (`*_fractional.nii.gz`, `dti_FA.nii.gz`, uncompressed
`.nii`). The only workaround is copying and renaming files to match the pipeline's names.

## Solution

The input of an ROI-only run becomes the **fitted inputs**: one file per role, each its own
path. Data Input shows one row per role, each with a **name pattern** (a glob), a path field
and a Browse button for that one file. An optional **fitted-maps folder** with an overall
Browse runs discovery, filling each row the user has not picked by hand from that folder
using the row's name pattern.

## Amendments to PRD 0028

| PRD 0028 | Becomes |
| --- | --- |
| 1 — fixed suffix globs in one folder | One name pattern per role, a glob relative to the fitted-maps folder, defaulting to the old glob; or a path picked by hand. |
| 2 — registration input inside the folder | The warp, brain mask and preprocessed DWI/gradients are roles like the maps; their default patterns keep the `registration/` prefix where they had one. |
| 4 — the folder is read-only | Every directory holding a selected file is read-only. |
| 10 — destination must not be the source | Applied to each distinct source directory: the output directory may not be it, inside it, or its parent. |
| 15 — the folder path is logged | Every source path is logged. |
| 19 — one folder field and a checklist | A folder field with overall Browse, then one row per visible role with a pattern, a path, a Browse button and its status. |
| Out of scope: foreign file naming | In scope through name patterns. FSL-order tensors remain out of scope. |

All other PRD 0028 decisions stand.

## Implementation Decisions

### Roles and name patterns

1. **Fixed, ordered roles**: `FA`, `tensor`, `V1`; `L2`, `L3`, `V2`, `V3` (ALPS-PAS or Both
   only); `warp`, `brain_mask`; `dwi_preproc`, `bvecs_preproc`, `bvals_preproc`.
2. **A name pattern is a full glob**, not a suffix token, so prefixes (`dti_FA*`), other
   wording (`*_fractional.nii.gz`) and `.nii` are all possible. Defaults equal the PRD 0028
   globs, including `registration/` for the warp and mask.
3. **Rows shown follow the run.** The PAS rows show only for ALPS-PAS or Both. With a warp,
   the brain-mask row shows and is optional and the preprocessed rows are hidden. Without a
   warp, the preprocessed rows show and are required, and there is no mask row (a
   user-supplied mask without a warp stays out of scope).
   *Amended 2026-12-16:* the warp, mask and preprocessed rows now show always, and the ones
   the run does not read are greyed out with the reason, so choosing or clearing a warp
   never adds or removes a row. What the run reads is unchanged.

### Engine

4. **The run receives resolved paths, not a folder.** `fitted_dir` in the batch config and
   pipeline state is replaced by a mapping from role to path. It is run placement: never
   written to a protocol file, never hashed. At run time the engine verifies each path and
   its header and never globs.
5. **Discovery is a separate engine function**: folder plus patterns gives, for each role,
   found, missing or ambiguous. The GUI calls it on folder Browse and pattern edits;
   `run --fitted DIR` calls it with the default patterns, so the CLI behaves as before.
6. **Ambiguity still blocks** (PRD 0028 decision 16): no dropdown, never the first match. The
   user narrows the pattern or picks the file by hand.
7. **`.nii` sources are gzip-compressed on import** into `{subject_id}_{role}.nii.gz`, so a
   results folder stays indistinguishable from a pipeline-made one.
8. **Subject id comes from the FA file's directory** under the ID-depth rule: always defined,
   since FA is required, and unchanged for single-folder data.

### GUI

9. **Hand-picked rows win.** Each row remembers whether its path was picked by hand or
   discovered. Discovery fills only discovered or empty rows; clearing a row makes it
   discoverable again; editing a pattern re-runs discovery for that role alone. This merge
   is a pure form-model decision, not adapter code.
10. **Name patterns are a remembered user preference**, stored with `QSettings`, with a
    "Reset patterns to defaults" link. Only patterns are remembered, never paths, the folder
    or the start-point selector (PRD 0028 decision 22 stands). This is the application's
    first saved preference.

### CLI

11. **No new flags here.** Per-file and per-pattern CLI flags are a follow-up issue, built on
    the engine API of decisions 4 and 5.

## Testing Decisions

Three existing seams, no new one:

- **ROI-only run through the batch route** with `FakeToolRunner`: scattered inputs, a renamed
  FA, a `.nii` source; every source directory byte-identical afterwards; every source path
  logged; output into any source directory refused before anything is written.
- **The engine's fitted-maps API**: discovery (default, custom, prefix and `registration/`
  patterns; missing; ambiguous; glob characters in the folder name); inspection over a role
  → path mapping; the per-directory output refusal.
- **The pure form model**: merge precedence, row visibility, subject id from FA, one Blocker
  per failing role, readiness agreeing with `validate_runnable`, GUI default patterns equal
  to the engine's.

## Out of Scope

- CLI per-file flags (follow-up issue).
- FSL-order tensors, a brain mask without a warp, more than one subject per run.
- Choosing among ambiguous matches from a list.
- Remembering paths, the folder or the start-point selector.

## Rejected Alternatives

- **Suffix tokens instead of globs** (`fractional`, with `*_` and `.nii.gz` added). Cannot
  express `dti_FA.nii.gz` or `.nii`.
- **A folder Browse that overwrites every matching row.** Silently discards a file the user
  chose deliberately, often the very file that lives elsewhere.
- **Name patterns in the protocol.** They describe how one user's data is named, not what
  the analysis is; putting them in the protocol would make a protocol less portable and
  change its hash for no scientific reason.
- **Refusing `.nii`.** Gzipping on import costs nothing and keeps the source read-only.
- **An editable Subject ID field.** Adds a decision the ID-depth rule already makes.
