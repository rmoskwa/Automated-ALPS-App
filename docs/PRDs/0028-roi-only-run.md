# PRD 0028 — ROI-only run

Status: Accepted · Date: 2026-12-13 · Grilled: 2026-12-13 · Source: A request for a way to
use only the automated ROI placement, for users who have already preprocessed and fitted
their data elsewhere.

This PRD also serves as the ADR of record for the decisions below.

---

## Problem Statement

A run always starts from raw DWI and executes every stage. The automated DTI-ALPS ROI
placement is the part of the application that other tools do not offer, but a user who
already holds fitted maps cannot reach it without repeating hours of preprocessing. The
`reanalyze` verb comes close, but it is CLI-only, works in place over an output directory
the application itself produced, and requires an existing registration warp.

## Solution

An **ROI-only run**: a run that starts from a **fitted-maps folder** instead of raw DWI. Its
stages are registration (skipped when the folder already holds a warp), ROI placement and
ALPS calculation. Denoising, Gibbs ringing removal, preprocessing and DTI fitting never run.

It is still a run. It goes through the batch route as a batch of one, writes an ordinary
results folder into the chosen output directory, and is available from both front ends: a
selector on the GUI's Data Input page and `dti-alps run --fitted DIR --output OUT`.

One subject at a time.

## Implementation Decisions

### Input contract

1. **The pipeline's own file set and suffixes.** Files are found by suffix glob in the
   fitted-maps folder: `*_FA.nii.gz`, `*_tensor.nii.gz` (MRtrix component order: D11, D22,
   D33, D12, D13, D23), `*_V1.nii.gz`, and `*_L2/_L3/_V2/_V3.nii.gz` when the ALPS method is
   ALPS-PAS or Both.
2. **Registration input.** Either exactly one `registration/*_jhu2subject_warp_coef.nii.gz`,
   or, when there is none, `*_dwi_preproc.nii.gz` with `*_bvecs_preproc` and
   `*_bvals_preproc`, which `dwi2mask` needs to build the brain mask.
3. **A present warp is always reused.** Presence is the only test; nothing verifies that the
   warp was computed from these maps. A missing brain mask is tolerated. There is no
   "re-register anyway" control: the user removes `registration/` from their folder.

### Where results go

4. **The fitted-maps folder is read-only input.** The run never writes to it.
5. **The maps are copied into `{output}/{subject_id}/`**, each renamed to
   `{subject_id}_{suffix}`, so the result is indistinguishable from a pipeline-made results
   folder and the viewer, Quality Report and `reanalyze` work on it unchanged.
6. **What is copied.** The fitted maps always. The inverse warp and brain mask when a warp
   is reused; the four transformed templates are regenerated. The preprocessed DWI and
   gradients are never copied, only read in place.
7. **Copy by protocol, not by folder contents.** `_L2/_L3/_V2/_V3` are copied only when the
   protocol's ALPS method needs them. Adaptive placement applies the crossing-fibre penalty
   only when `_L2/_L3` exist, so copying whatever is present would make an ALPS-LAB result
   depend on the folder. Same protocol, same placement, whichever way the run started.
8. **Subject id** comes from the fitted-maps folder's path through `subject_id_from_path`
   and the existing ID-depth rule.
9. **Retention flags apply unchanged** to the files that exist in the output folder. Flags
   for files the run never produces have no effect.
10. **Destination must not be the source.** The run refuses to start when the output
    directory is the fitted-maps folder or its parent. Otherwise an existing
    `{output}/{subject_id}/` is handled as today: skipped on resume when the completion
    marker's protocol hash matches, reprocessed when it does not.

### Engine

11. **Batch route.** `BatchRunner` → `PipelineRunner` with the early stages skipped. Same
    worker messages, completion marker, CSVs and Batch Results screen. `reanalysis.py` is
    not used.
12. **No new stage and no new worker message.** The copy-in and the warp reuse are `Log`
    lines. The closed `WorkerMessage` union is unchanged.
13. **Protocol.** One new field, `start_from`, with values `"raw"` and `"fitted"`. Every
    other field is written as today, so the early-stage options are inert in a fitted run
    but still part of the protocol hash. The fitted-maps folder path is run placement and is
    never written to a protocol file. A protocol file saved from an ROI-only run reloads as
    ROI-only.
14. **Preflight takes the start point.** An ROI-only run requires the FSL registration and
    warp tools, plus `dwi2mask` only when the folder has no warp. It never requires
    `dwidenoise`, `mrdegibbs`, `dwifslpreproc`, `eddy`, `dwi2tensor` or `tensor2metric`.
15. **Provenance.** The fitted-maps folder path is written to the run log only. The
    completion marker and results CSV keep their schema.

### Input checks

16. **Ambiguity.** A suffix that matches more than one file is refused, not resolved by
    taking the first.
17. **Header checks** when the folder is chosen: all maps share one grid, the tensor has 6
    volumes, each `_V*` has 3.
18. **Tensor-order check** before ROI placement: inside the brain mask where FA > 0.2,
    volumes 1 and 2 must be positive and of the same magnitude as volume 0. An FSL-order
    tensor holds Dxy and Dxz there, and would otherwise give wrong ALPS-LAB values without
    an error. A failure is a subject failure with a message naming the cause. The mask is
    the one imported with the warp, or the one registration makes, so without a warp the
    check runs after registration. FA alone is not enough: `tensor2metric` without `-mask`
    writes high FA over the background noise, where the diagonal takes either sign. A
    folder with a warp and no mask is checked inside FA > 0.2 alone, and says so.

Checks 16 and 17, and every missing required file, are Run blockers targeting Data Input in
the GUI, and an error before anything is written in the CLI.

### GUI

19. **The switch** is a two-option selector at the top of Data Input: "Start from: Raw DWI /
    Fitted maps (ROI-only)". Choosing "Fitted maps" replaces the subject-folder list, the
    Common Parameters group and the staging controls with one folder field and a checklist
    of files found and missing, including "registration: reusing existing warp" when that
    applies. The Output Directory field stays.
20. **Pages for stages that will not run are hidden**, not greyed out: synB0-DISCO and the
    dwidenoise, mrdegibbs, dwifslpreproc/eddy, dwi2tensor and tensor2metric pages. Their
    form values are kept, so switching back restores them. ROI Placement, Output Setup,
    Registration, the results pages and the Console remain.
21. **Readiness strip** reads "✓ Ready to run 1 subject (ROI-only)".
22. **The selector is not remembered between launches.** The app opens on "Raw DWI"; the
    selector changes only by the user's click. The GUI does not load protocol files
    (PRD 0024).

### CLI

23. `dti-alps run --fitted DIR --output OUT`, mutually exclusive with `--subjects` and
    `--dwi`. It takes `--sphere`, `--square`, `--roi-method`, `--method`, `--fa-threshold`,
    `--id-depth`, `--config`, `--resume` and `--dry-run`.
24. **Flags for stages that will not run are a usage error** when combined with `--fitted`:
    `--pe-dir`, `--readout`, `--rpe-scheme`, `--rpe`, `--synb0-dir`, `--no-denoise`,
    `--no-degibbs`, `--staging`.

## Testing Decisions

- An engine test drives an ROI-only run over a synthetic fitted-maps folder with a fake
  `ToolRunner`, once with a warp present (no registration commands issued) and once without.
- The source folder is asserted byte-identical after the run.
- The copy-by-protocol rule, the ambiguity refusal, the header checks and the tensor-order
  check each get a direct test; the tensor-order test uses a tensor permuted into FSL order.
- `compute_blockers` and `compute_readiness` are tested for the fitted start point, keeping
  their agreement with `validate_runnable`.
- Protocol round-trip and hash tests cover `start_from`.
- Preflight is tested for the fitted start point with and without a warp.
- CLI tests cover the mutual exclusion and each rejected flag.

## Out of Scope

- **More than one subject per ROI-only run.**
- **Foreign file naming** (for example FSL `dtifit`'s `dti_FA`) and **FSL-order tensors**.
  The UI states the required naming and tensor order.
- **A brain mask supplied by the user or derived from FA**, which would let fitted maps
  alone suffice but adds a second masking route with different registration behaviour.
- **Starting from preprocessed DWI** (running DTI fitting but not preprocessing).
- **Merging `reanalysis.py` into the batch route.** `reanalyze` is unchanged. The two differ
  in input ownership: reanalysis edits a results folder the application owns; an ROI-only
  run imports a folder it does not.

## Rejected Alternatives

- **Writing in place**, treating the selected folder as the subject directory and its parent
  as the output directory. A one-subject run would rewrite the parent's shared
  `alps_results*.csv`, destroying the rows of every sibling subject, and would modify data
  the application did not produce.
- **Copying whatever optional maps are present.** See decision 7.
- **A separate verb.** It is a run with a later start, so it stays under `run` and shares
  the protocol, the completion marker and the resume rule.
