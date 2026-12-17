# CONTEXT — ubiquitous language for autoDTI-ALPS

The shared vocabulary for this codebase. Names here are load-bearing: use them in
code, commits, and reviews. Architecture terms (module, interface, seam,
adapter, depth, leverage, locality) come from the `/codebase-design` skill and are
not redefined here. Change history lives in `docs/PRDs/`, not here.

## The engine / GUI split

- **Engine** — the `dti_alps/processing/` package: the distributable analysis core.
  It imports **no GUI toolkit** (`PySide6`, `tkinter`) — not directly, and not via
  `dti_alps.gui`. The dependency arrow points one way only: **`gui → processing`, never
  the reverse**. Pinned by a subprocess import-guard test that asserts the *property*
  (no toolkit resident after importing an engine module), not merely the proxy (no
  `dti_alps.gui` resident).
- **GUI** — the `dti_alps/gui/` package. Holds Qt-free **presentation models** (see
  *ResultModel*, *ViewerModel*) that carry GUI text and shaping but import no PySide6,
  plus the Qt **adapter** layer that renders them.
- **Adapter** — the PySide6 layer (`gui/app.py`, `gui/viewer.py`). It reads widgets,
  calls a presentation model or engine function, and applies the returned plain data to
  widgets. It owns all phrasing, colour, truncation, and dialog type; the engine and the
  presentation models carry no widget code.

## Front ends

The engine has two, and neither is a client of the other.

- **Front end** — a package that drives the engine for a user: the **GUI**
  (`dti_alps/gui/`) or the **CLI** (`dti_alps/cli/`). Each owns its own phrasing and
  its own presentation model over the same worker message stream; neither imports the
  other.
- **Verb** — a CLI subcommand naming one thing the tool does: `run`, `reanalyze`,
  `report`, `view`, `gui`. `run` is the only one that executes the full pipeline; the
  rest operate on an output directory a run already produced.
  _Avoid_: mode, command, action.

## Stages and pages

- **Stage** — one processing step the engine runs on a subject. In run order:
  denoising, Gibbs ringing removal, preprocessing (dwifslpreproc, or eddy in synB0
  mode), DTI fitting, registration, ROI placement, ALPS calculation. A stage may run
  more than one tool: DTI fitting runs dwi2tensor and tensor2metric. Stages are named,
  never numbered, because which stages run depends on the protocol.
  _Avoid_: "stage N"; calling an input form or a results view a stage.
- **Diffusion data** — the acquired diffusion-weighted images with their gradients
  (bvecs, bvals), whatever the scheme: DTI or any other diffusion acquisition. One
  acquisition found by discovery is a **diffusion run**.
  _Avoid_: DWI (read by many as a three-direction acquisition); "raw DWI".
- **Full pipeline** — a run that starts from raw **diffusion data** and runs every
  stage, preprocessing included. The counterpart of an **ROI-only run**; the GUI's
  "Run:" choice offers the two. The protocol's `start_from: raw` names it by its input.
- **ROI-only run** — a run that starts from **fitted inputs** instead of raw
  diffusion data, for a user who preprocessed and fitted elsewhere and wants only the automated
  placement. Its stages are registration (skipped when the fitted inputs include a
  warp), ROI placement and ALPS calculation; denoising, Gibbs ringing removal,
  preprocessing and DTI fitting never run. It is still a run: same batch route, same
  results on disk. Where a run starts is part of the protocol. It may take many
  subjects, one per fitted-maps folder, each carrying its own fitted inputs.
  _Avoid_: ROI-only mode ("mode" already means placement mode and synB0 mode);
  confusing it with reanalysis, which re-places ROIs in place over an output
  directory a run already produced.
- **Fitted inputs** — the input of an ROI-only run: one file per role, each its own
  path, wherever it lives. The roles are the maps (`FA`, `tensor` in the declared
  **tensor order**, `V1`, and `L2/L3/V2/V3` for ALPS-PAS), plus either a registration warp (with
  an optional brain mask) or the preprocessed diffusion data and gradients needed to make one.
  Every file is read-only input: the maps are copied into the run's output directory
  under the pipeline's own names, and no source directory is ever written to. The
  paths are run placement, not protocol.
  _Avoid_: preprocessed folder (preprocessing is an earlier stage than fitting).
- **Fitted-maps folder** — one subject's folder of fitted inputs, searched by the name
  patterns. Optional for a single subject, whose files may instead be **picked by
  hand** from anywhere; with two or more subjects every subject is a fitted-maps
  folder and nothing is picked by hand. The CLI always takes one (`--fitted DIR`)
  and lays `--fitted-file ROLE=PATH` over it, its form of picking by hand.
- **Folder layout** — the assumption that every fitted-maps folder in a run names its
  files the same way, so one set of name patterns finds every role in every folder.
  All or nothing: a folder either fits the layout or has an issue; it is never
  adjusted on its own.
  _Avoid_: template subject (no folder is privileged; the patterns are the layout).
- **Folder issue** — a fitted-maps folder in which a role the run reads is missing,
  ambiguous (its pattern matches more than one file) or fails the header check. A run
  does not start while any folder in it has an issue; the folder is fixed on disk or
  removed from the run.
- **Tensor order** — the one choice, for the whole run, of the component order every
  subject's fitted tensor was written in: MRtrix3 (`dwi2tensor`: D11, D22, D33, D12,
  D13, D23, the default) or FSL (`dtifit`: Dxx, Dxy, Dxz, Dyy, Dyz, Dzz). An FSL-ordered
  tensor is rewritten into MRtrix order as it is imported, so the results folder holds
  one order whatever the source. The tensor-order check then refuses a tensor whose
  declared order is wrong. Part of the protocol (`tensor_order`), since it says what
  the data is; a full-pipeline run ignores it. The CLI sets it with
  `--tensor-order mrtrix|fsl`, which wins over the protocol file's.
- **Warp reuse** — the one choice, for the whole run, of whether each subject's
  registration warp is read from its fitted inputs (registration skipped, and a
  missing warp is a folder issue) or made by registration for every subject.
- **Name pattern** — the glob that discovery matches, relative to the fitted-maps
  folder, to find one role's file: `*_FA.nii.gz` by default, `*_fractional.nii.gz` or
  `dti_FA.nii.gz` for data named another way. Describes how the user's data is named,
  so it is neither protocol nor run placement but a remembered user preference. The
  CLI remembers none: it takes each one that is not the default as
  `--fitted-pattern ROLE=GLOB`.
  _Avoid_: extension (`_fractional` is not one); suffix (a pattern may be a prefix).
- **Page** — one screen of the GUI that the user navigates to. A page may configure a
  stage, but it isn't one: Data Input, synB0-DISCO, Output Setup, Batch Results,
  Results Viewing, Quality Report and the Console are pages that are not stages. Pages
  aren't numbered, because the user doesn't have to visit them in order.
  _Avoid_: "Stage N" as a page title.
- **Advanced processing** — the pages that each configure one tool's options
  (dwidenoise, mrdegibbs, dwifslpreproc or eddy, dwi2tensor, tensor2metric,
  registration), where the defaults suit almost every analysis. Hidden until the user
  asks for them. Changing an advanced setting changes the protocol just as any other
  setting does; "advanced" describes who needs the page, not how much the setting
  matters.
  _Avoid_: expert mode, hidden settings.

## Protocol vs run placement

The two unlike halves of a batch configuration. The distinction is what makes an
analysis shareable, and it is load-bearing wherever configuration is written to disk.

- **Protocol** — the portable description of *what the analysis is*: where the run
  starts (raw diffusion data or fitted maps), which stages run,
  the acquisition parameters, every per-stage tool option, the ROI shapes and ALPS
  method, the adaptive search envelope, which outputs are kept. Contains nothing
  machine-specific, so it can be published beside a methods section or handed to a
  collaborator unchanged. This is the only thing a **protocol file** carries.
  _Avoid_: config, settings, preset.
- **Run placement** — where one invocation lands: the output directory, the staging
  choice, and each subject's fitted inputs in an ROI-only run. Machine- and invocation-specific, and never serialized into a protocol file.
  _Avoid_: output config (that name already means the retention flags).
- **Protocol hash** — a stable digest of a protocol, stored beside a subject's results
  so a later run can tell whether it was produced under the *same* analysis.
- **Completion marker** — the per-subject results artifact carrying that subject's
  status, ALPS values, and protocol hash. Its presence with a matching hash is what
  makes a subject skippable on resume; a mismatch means the subject is reprocessed.

## Subject identity

- **Subject id** — the name a discovered run is filed under: it is both the
  per-subject output directory name and the key of a row in the results CSV. Derived
  from the data's path, so two runs that resolve to the same id would overwrite each
  other — a **collision**, which the engine refuses to start on rather than resolving
  silently.
  _Avoid_: subject name, participant id.

## The results-on-disk contract

The artifact the engine writes and the viewer/reports read. Owned by
`processing/results_layout.py`.

- **ROI type / token** — the machine name of an ROI configuration as it appears on
  disk: `rois` (the default 2.5 mm sphere), `sphere3`, `square6`, `square4p5`,
  optionally suffixed `_adaptive`. The engine speaks **tokens**; the GUI maps a token
  to a **display name** (`"Square 6.0mm"`, `"Sphere 2.5mm (a)"`) for the user. The
  voxel-count tokens `squarev4` / `squarev9` are retired and no longer recognised.
- **Geometry → token** — `shape_token(shape_type, size_mm)` is the single home
  for turning an ROI *geometry* (a kind plus one size in mm: a sphere's radius, a
  square's side length) into its base token, including the **default collapse**: the
  default 2.5 mm sphere is the bare `rois` token, every other sphere is
  `sphere{radius}` (`3.0 → sphere3`), and a square is `square{length}` with the same
  number formatting (`4.5 → square4p5`, `6.0 → square6`). Every writer calls it, so
  the default sphere cannot land in `rois_sphere2p5/`. An unknown kind raises.
- **ROI directory** — `rois/` for the default, `rois_{token}/` otherwise
  (`{token}_adaptive` when adaptive; the adaptive default is `rois_adaptive/`, not
  `rois_rois_adaptive/`). Built by `roi_dir_name`, parsed by `parse_roi_dir`.
- **ALPS results CSV** — `alps_results.csv` for the default, `alps_results_{token}.csv`
  otherwise (`alps_csv_name`). A run writes **one CSV per shape token**; the whole set
  is named by `alps_csv_names(tokens)`, shared by the batch writer and the
  results-screen footer so the count the GUI shows cannot drift from the files on disk.
- **ALPS column schema** — the canonical column names of the results CSV
  (`Left/Right Hemisphere ALPS-LAB/-PAS`, `Combined ALPS-*`, plus the legacy
  no-suffix `…ALPS`), ordered by `alps_columns(method)`. `read_alps_csv(path) ->
  AlpsTable` is the one typed reader; it detects the **ALPS method** (`ALPS-LAB`,
  `ALPS-PAS`, or `Both`) from the present columns.
- **Writer twin** — `write_alps_csv(path, table)` is the inverse of `read_alps_csv`
  over the same `AlpsTable`, so `read(write(table))` round-trips. It emits only the
  suffixed columns, never the legacy ones. Every CSV writer converts its results to an
  `AlpsTable` and writes through it.
- **Producer/consumer pair** — an on-disk filename defined once as a template, with a
  name builder for the writers and a glob for the readers, so the written name and the
  glob that finds it cannot drift. Three instances:
  - **ROI-mask identity** — the four canonical mask names (`ROI_NAMES`), filed as
    `{subject}_{roi_name}.nii.gz` via `roi_mask_name` / `roi_mask_glob`.
  - **Brain mask** — the `dwi2mask` native-space mask in `registration/`, filed as
    `{subject}_brain_mask.nii.gz` via `brain_mask_name` / `brain_mask_glob`. Always
    kept on disk, so the viewer can rely on it for the focused-view toggle.
  - **Inverse warp** — the JHU-to-subject warp in `registration/`, filed as
    `{subject}_jhu2subject_warp_coef.nii.gz` via `inverse_warp_name` /
    `inverse_warp_glob`. Written by registration and by the fitted-maps import;
    found by reanalysis, and the default name pattern of the `warp` role.
  - **Fitted-maps import** — `processing/fitted_maps.py`, working from the **fitted
    inputs** as a role → path mapping **per subject** (`SubjectFiles.fitted_inputs`:
    each subject of an ROI-only run carries its own, and there is no batch-wide one.
    Run placement: never in a protocol file, never hashed, and not a `BatchConfig`
    field at all). The paths are resolved before the run; the engine never globs
    during one. `ROLES` is the fixed, ordered role list
    and `DEFAULT_PATTERNS` each role's default name pattern.
    `discover_fitted_inputs(folder, alps_method, patterns)` reads names and reports
    each role found, missing or ambiguous, and its `paths` are the mapping a front
    end passes on. `expand_fitted_folders(folder, patterns)` turns a picked folder
    into the fitted-maps folders it stands for: the folder itself when the FA
    pattern matches in it, otherwise every folder directly inside it, matching or
    not (and the folder itself when there is none inside). These two are the only
    code that globs.
    `inspect_fitted_inputs(inputs, alps_method)`, `check_fitted_run(config, subject)`
    (the refusal before anything is written) and `import_fitted_maps` work from the
    mapping alone. `check_fitted_subjects(config, subjects)` is what the batch route
    asks before the first subject starts: `check_fitted_run` for every subject, and
    no subject's output folder linked into another subject's inputs.
    `run_roles(alps_method, reuses_warp)` is the one home of which roles a
    run reads (PRD 0030 decision 3): the maps, then the warp and brain mask when
    the warp is reused, or the preprocessed diffusion data and gradients when it is not. A
    front end settles **warp reuse** before it builds the mapping, so in the
    mapping a `warp` path means the warp is reused. The output directory may not
    be, be inside, or be the parent of any directory holding a fitted input, and
    the import logs every source path.

## The worker message stream

The typed protocol a background worker sends to a front end. Produced in `processing/`
(so it stays Qt-free) and owned by `processing/messages.py`.

- **Worker message** — one progress event on the worker queue, a frozen dataclass. The
  closed set is the **WorkerMessage** union: the batch lifecycle (`BatchStart`,
  `SubjectStart`, `SubjectComplete`, `BatchComplete`, `BatchSuccess`, `BatchPartial`,
  `BatchCancelled`) plus the shared `Log`, `Stage`, and `Error`. Only the batch route
  produces messages — every job, even one subject, runs as a batch.
- **Closed union** — `ResultModel.handle` dispatches over the whole union and
  **raises** on an unmembered message (no silent drop). A new member is a test-caught
  gap, not a log line that vanishes at runtime.

## Presentation models (Qt-free, GUI-side)

- **ResultModel** (`gui/result_model.py`) — a *translator*: `handle(msg) ->
  list[Intent]` turns a worker message into ordered **view-intents** the adapter
  applies (`AppendLog`, `SetRowStatus`, `ShowBatchResults`). Owns **all** log phrasing,
  including the stage-id → display-name map, so a `Stage` message leaves the model as a
  fully-phrased `AppendLog`.
  - **BatchResultsView** — the finished batch results screen as plain data (title,
    summary, output dir, CSV count, ordered **ResultColumn**s, pre-formatted rows),
    built by the pure `build_batch_results_table(batch_state)`. The adapter renders it
    with a generic column loop. The live-panel twin of *render_dec_slice*.
- **ViewerModel** (`gui/viewer_model.py`) — the Results Viewer's stateful **session
  model**. Not a translator (there is no message stream); a session object with
  command/query methods returning plain data.
  - **SessionView** — the result of `load_session(folder)`: ROI options, the detected
    ALPS method, and the ordered `SubjectRecord`s. Its sibling is **LoadError(kind,
    payload)** — errors-as-data; the adapter owns the messagebox phrasing.
  - **SubjectRecord** — a frozen value record of one subject's paths (FA, V1, ROI masks
    by token, optional brain mask). Holds no decoded arrays and no metrics.
  - **MetricsView** — the ALPS numbers for the current `(roi_type, subject)`, shaped
    for display.
  - **render_dec_slice** — the pure rendering function: DEC (direction-encoded colour)
    from |V1|, FA windowing, optional brain-mask blackening, ROI overlay, and per-view
    orientation, returning a finished uint8 RGB picture. The brain mask is applied to
    the *finished* image and *before* the ROI overlay, so it never alters in-brain
    pixels and never hides an ROI. Zoom, pan, and toolkit conversion stay in the
    adapter.
  - **Window/level (FA windowing)** — FA is the *intensity* channel of the DEC image
    (hue comes from |V1|); brightness/contrast is a window over FA. The **default
    window** (`ViewerModel.default_window()`) is derived from the whole FA volume, so it
    is stable across slices; it is recomputed on subject-select and never carried
    across subjects.
  - **ResultsViewerPanel** (`gui/viewer.py`) — the reusable Qt widget that is
    ViewerModel's adapter: the whole viewer surface as one host-agnostic `QWidget`.
    Both hosts embed the same class — the standalone `dti-alps view` window and the
    main app's **"Results Viewing"** page. Self-sufficient (no menu bar). The
    **brain-mask** checkbox is disabled for a subject with no mask on disk. Loading is
    on-demand only; a finished run does not auto-populate it.
  - **Radiological image interaction** — the image pane follows the PACS mouse
    convention (left-drag window/level, right-drag zoom, middle-drag pan, wheel
    slice). All zoom/pan/window state is adapter-owned transient cursor state; the
    pixel math stays in *render_dec_slice*.
- **QualityReportModel** (`gui/report_model.py`) — the **Quality Report** page's model,
  the read-side sibling of ViewerModel over the same results-on-disk contract and the
  GUI companion to the `report` verb. It reuses the compute leaf `processing/report.py`
  **unchanged**, composing it over a chosen **subject subset** — a capability the
  whole-folder `report` verb does not have. Errors-as-data, as ViewerModel.
  - **QualityReportView** — the plain-data grouped table for one *(shape × subject
    subset)*: four **metric groups** (`Directional Alignment (V1)`, `Angular Dispersion
    (V1)`, `Fractional Anisotropy`, `Radial Asymmetry (λ2/λ3)`) × the four ROI columns,
    one pre-formatted row per subject. Rendered as a two-tier grouped header, the twin
    of the CLI CSV's two header rows. Radial Asymmetry is empty for a LAB-only run.
    - **Quality warnings** — a cell is flagged when its metric crosses a **quality
      threshold** (`QUALITY_WARN_*` in `processing/constants.py`): directional
      alignment and FA warn when *low*; angular dispersion and radial asymmetry warn
      when *high* (`None` never warns). Computed from the raw floats, never re-parsed
      from formatted strings. The adapter owns only the highlight colour.
  - **Report worker** (`processing/report_worker.py`) — a Qt-free thread running the
    subset compute, cancellable between subjects. It pushes its **own** small message
    set on a **separate channel**: these are deliberately **not** members of the
    WorkerMessage union, so a report event can never leak into pipeline dispatch.
- **ROI shapes list** (`gui/form_model.py`, `FormState.roi_shapes`) — the ordered list
  of shapes a GUI run loops over, each a frozen **RoiShape**(`kind`, `size_mm`): a
  sphere's radius or a square's side length, in mm. Built in the ROI Placement tab by
  an **editor row** (kind, one size spin box, **Add**) whose labels and ranges come
  from the engine's `ROI_SHAPE_SIZES`. It starts with Sphere 2.5 mm, has no cap, and
  keeps insertion order — the order the run processes and writes results. A shape
  cannot be added twice; clicking a row loads it into the editor (no in-place edit).
  An **empty** list is a Run blocker ("Add at least one ROI shape"), never a silent
  default. Rows are labelled like ViewerModel's `roi_display_name`. Any in-range size
  can be entered, so the input vocabulary is now **open**, like the on-disk one. The engine never imports `RoiShape`; it sees
  only the `geometry` dict inside `BatchConfig`. _Retired:_ the **ROI shape catalog**
  (`ROI_SHAPES`, the closed checkbox vocabulary of PRD 0015) and its "nothing
  selected" fallback.
- **Shape preview model** (`gui/shape_preview_model.py`) — the Qt-free model behind the
  ROI Placement tab's **shape preview**. `build_shape_preview(kind, size_mm,
  voxel_size_mm)` (an (x, y, z) triple) builds the editor's draft with
  the engine's own `create_shape_mask` on a small synthetic grid and returns a frozen
  **ShapePreview** of plain data: the ideal outline, the mask's voxels on the centroid
  slice (a sphere is shown as that cross-section), voxel counts, captions and the view
  extent. The widget (`gui/shape_preview.py`) only paints, so the preview cannot show a
  voxel the engine would not produce.
  - **Fibre schematic** — one hemisphere in axial view, projection band left and
    association band right: each 10 mm wide with a 2 mm gap, centres 12 mm apart. The
    draft is drawn on both, centred on a voxel at each band's centre. These are drawing
    constants that live beside the model; the engine never reads them.
  - **Preview voxel size** — three independent values, X / Y / Z: X and Y 1.0–3.0 mm,
    Z 1.0–6.0 mm, each default 2.0. In-plane voxels are drawn to scale (a rectangle
    when X ≠ Y); Z is through-plane, so it shows only in the voxel total. A preview aid
    only: entered by hand, not in `FormState`, not persisted, never sent to the engine.
- **Form model** (`gui/form_model.py`) — the Qt-free **input model**: pure builders
  over a **FormState** snapshot, the input-side mirror of ResultModel (form snapshot →
  domain objects). Toolkit lifecycle is guarded in the adapter's snapshot step, never
  in the model.
  - **FormState** — a flat frozen snapshot of *raw* widget values (including per-option
    **OptionState**(`enabled`, `value`, `type`)). Holds raw values, never resolved
    config; all interpretation lives in the builders.
  - **build_batch_state(form_state, subjects, fitted) -> BatchState** — the pure builder,
    mapping the ROI shapes list to geometry dicts in order (no fallback). Its `OutputConfig` assembly is also public as
    `collect_output_config(output_flags)`.
  - **compute_readiness(form_state, subjects, missing_tools, fitted) -> Readiness** — the pure
    Run-button decision, with each condition computed independently so the GUI can say
    *why* a run is blocked. It agrees with the pre-flight `validate_runnable` by
    construction, not by calling it. Readout validity uses `is_readout_valid`, *not*
    `resolve_readout_time` (which coerces bad input to a default).
  - **compute_blockers(form_state, subjects, missing_tools, fitted) -> list[Blocker]** — the wording side of
    the same decision: one **Blocker** (display `text` + nav `target`) per outstanding
    requirement, in nav-flow order, empty exactly when `can_run`. The readiness strip's
    **only** phrasing home.
    - **Blocker target** — a semantic page id (`NAV_DATA_INPUT`, `NAV_SYNB0`,
      `NAV_ROI`, `NAV_OUTPUT_SETUP`) naming *where to send the user* without importing a widget;
      the adapter maps each to its page. `NAV_NONE` means no page fixes it, so the row
      is plain text, not a link.
  - **Start point in the form** — `FormState.start_from`, `fitted_folders` and `fitted_rows`: one
    **FittedRow** per role (its path, whether it was **picked by hand** or
    discovered, and the matches of an ambiguous discovery). The adapter holds the rows
    for the session and changes them only through `merge_discovery` (after the engine
    searched a fitted-maps folder), `pick_fitted_file` and `clear_fitted_row`:
    rows picked by hand win, discovery fills the rest, and clearing a row hands it
    back to discovery. `FormState.reuse_warp` is **warp reuse**: the fitted-maps
    panel's "Reuse each folder's registration warp" checkbox, off on every
    launch, never saved and never in a protocol file (PRD 0031 decisions 7 and
    15). `read_fitted_roles` is the engine's `run_roles` asked with the form's
    ALPS method and that flag, never with what the warp row holds; `fitted_inputs`
    (what `fitted_subjects` puts on the subject) is those rows' paths, so
    a warp that is not reused is not a fitted input.
    `visible_fitted_roles` is wider: the maps the ALPS method reads and every
    registration row, so toggling warp reuse never adds or removes a row.
    A row shown but not read is drawn greyed out (`NOT_READ`), its path kept but
    never read: the warp and brain mask with warp reuse off, the preprocessed
    diffusion data and gradients with it on.
    `FormState.fitted_folders` is the **fitted folder list**: one **FittedFolder**
    per listed fitted-maps folder (its path and the engine's discovery and
    inspection of it, which the adapter passes in and renews on an Add, Re-check,
    a pattern edit, an ALPS-method change and a warp-reuse toggle). The adapter
    holds the list for the session, beside the raw subject list and independent
    of it; neither is saved. `add_fitted_folders` decides an Add (a folder
    already listed is ignored; one that would make the list two or more while a
    row is picked by hand is refused, with the wording), `remove_fitted_folders`
    a removal, and `rows_for_folders` keeps the rows showing the first folder.
    With **at most one** folder the rows are the run's input, as before:
    `fitted_subjects(form_state)` is the FA row's directory, named by the ID-depth
    rule and carrying the rows' fitted inputs; a **FittedStart** the adapter
    passes in, like `missing_tools`, carries the engine's inspection of them and
    its output-refusal answer; and each missing or ambiguous role and each failed
    header check is its own Blocker targeting Data Input, a warp that is to be
    reused and is not there among them ("No registration warp to reuse"). With
    **two or more** (`has_several_folders`) the list is the input:
    `fitted_subjects` is one subject per folder, issue or not, named by the folder
    under the ID-depth rule and carrying `fitted_folder_inputs` (what its
    discovery found of the roles read); the rows are read-only
    (`can_pick_fitted_by_hand`); and every folder issue collapses into the one
    Blocker "N folders have issues", the ready text counting the subjects.
    `fitted_folder_views` is the list's rows (Subject ID, folder, and a binary
    status worded "OK" or as a short summary of the folder issue, such as
    "2 missing, 1 ambiguous, header mismatch", counted from the role table the
    folder shows; the adapter tints an affected row amber). With two or more,
    the role table shows the **selected folder** (`FormState.selected_fitted_folder`,
    kept in range by `shown_fitted_folder`): after an Add the first affected
    folder (`folder_selected_after_add`), else the first; after a Remove the
    selected folder if kept, else the one moved into its place
    (`folder_selected_after_remove`). Conditions of stages that will not run (readout,
    reverse PE, synB0 folder) never block. `fitted_row_views`, `hidden_pages` and
    `preflight_query` are the other decisions the adapter delegates. The selector
    is never persisted: the app opens on the full pipeline every launch.
    `FormState.fitted_patterns` is each role's name pattern, changed only through
    `with_fitted_pattern` (a blanked one goes back to its default). A pattern edit
    is `merge_discovery` narrowed to `changed_pattern_roles` (`roles=`), so every other row
    keeps what it has. `gui/pattern_settings` keeps the patterns in `QSettings`:
    `custom_fitted_patterns` picks what is stored (only those that differ from
    the default) and `remembered_fitted_patterns` what a launch makes of it.

## Preflight

- **Preflight** — `processing/commands.preflight(use_synb0, start_from, reuses_warp) ->
  list[str]`: the external commands this run invokes but cannot find on PATH. It lives in the **engine**
  so both front ends ask the identical question; only the reaction differs — `run`
  prints a report and exits 3, the GUI raises a `NAV_NONE` Blocker that disables Run.
  The route matters (synB0 drops `dwifslpreproc` and demands `eddy`). So does the start
  point: an ROI-only run needs only the FSL registration and warp tools, plus
  `dwi2mask` when the warp is not reused (`reuses_warp` is **warp reuse**: the
  GUI's `preflight_query` passes the form's flag, the CLI whether the folder
  holds a warp). The adapter does
  the PATH probe and passes `missing_tools` in, keeping the form model pure.

## The readiness strip (GUI adapter)

- **Readiness strip** — the always-visible band under the Run/Cancel toolbar that
  turns readiness into a guided checklist. Three states: **blocked** (the Blocker rows
  as amber to-do links), **ready** (`Readiness.ready_text`: "✓ Ready to run N subjects",
  or "✓ Ready to run 1 subject (ROI-only)"), **running** (points
  to the Console). Never red — a blank first launch is a checklist, not an error list.

## Science terms (brief)

- **DTI-ALPS index** — Taoka's diffusivity-along-perivascular-space measure:
  `mean(Dx_proj, Dx_assoc) / mean(Dperp_proj, Dperp_assoc)`. See
  `processing/alps_calculation.py` for the authoritative formula and the
  ALPS-LAB / ALPS-PAS distinction.
- **Projection / association ROI** — the Superior-Inferior and Anterior-Posterior
  fibre regions sampled left and right; the four canonical masks are
  `left_proj`, `right_proj`, `left_assoc`, `right_assoc`.

## ROI placement (pure science)

The geometry / quality / search cluster that decides *which voxels* the ALPS formula
reads. A dependency-free, numpy-only leaf, `processing/roi_placement.py`: arrays in →
masks/tuples out.

- **ROI mask creators** — `create_sphere_mask` (radius in mm) and `create_square_mask`
  (side length in mm, on the centroid's single axial slice). Both use mm distance on
  voxel centres with an **inclusive** boundary (`dist² ≤ r²`; `|Δx|, |Δy| ≤ L/2`), so
  anisotropic voxels are honoured. A square is therefore always odd-sized and centred
  (on 2 mm voxels: 2.0–3.5 mm → 1 voxel, 4.0–7.5 mm → 3×3, 8.0–10.0 mm → 5×5); a 2×2
  block is not expressible. `create_shape_mask` dispatches by kind and raises on an
  unknown one. Size ranges (sphere 1.0–6.0 mm, square 2.0–10.0 mm) live once in
  `processing/constants.py` (`ROI_SHAPE_SIZES`), read by the CLI validators and the
  protocol reader.
- **ROI quality score** — `calculate_roi_quality` returns `(purity,
  direction_strength, mean_fa, combined)` with `combined = purity · direction · FA`,
  then a **crossing-fiber penalty** `sqrt(1.8/ratio)` applied *only* when mean λ2/λ3
  (over λ3>0 voxels) exceeds **1.8** (Georgiopoulos et al. 2024).
- **Joint pair-refinement** — `adaptive_roi_pair_placement` searches a window around
  both template centroids and returns the (proj, assoc) pair maximizing the **geometric
  mean** of their scores, subject to the **Y/Z pair-offset constraint** that keeps
  both ROIs on the same X-direction pathway. A degenerate neighbourhood keeps the
  original centroids and returns score `−1`.
- **ROI placement method** — the closed tri-state vocabulary (`ROI_METHOD_OPTIONS` in
  `constants.py`): **Standard**, **Adaptive**, or **Both**. Spelled identically
  wherever it is set — `run --roi-method`, `reanalyze --roi-method`, the GUI combo.
  - **Placement mode** — one *pass*: the `adaptive` boolean the placement leaf takes.
    `placement_modes(method)` is the single expansion of a method into its passes, so
    the pipeline and reanalysis cannot disagree about "Both". Standard runs first. An
    unknown value **raises** rather than silently running Standard.
- **Adaptive search envelope** (`AdaptiveSearchConfig`, in `constants.py`) — the
  five-integer tuning of joint pair-refinement, each settable 1–4: the **search
  window** `search_x / search_y / search_z` (how far each ROI may move from its
  template centroid) and the **pair-offset constraint** `max_pair_y_offset / max_pair_z_offset` (how far
  the association ROI may diverge from the projection ROI). Ignored by Standard.

## Native ROI placement (the IO shell)

The single IO shell that composes the pure ROI-placement kernels into masks on disk:
`processing/native_placement.py`, the *paths in → mask files out* twin of the pure
leaf. Both the pipeline (`registration/fsl.py`) and reanalysis call it.

- **place_rois_in_native** — one shape × one placement mode over the four ROI
  templates, from template transform to saved masks. Takes resolved paths and a
  required `applywarp_cmd` (it never falls back to `PATH`, so FSLDIR-only installs
  work). Raises **ROIPlacementError**, which each caller wraps in its own result type;
  the shell never imports those (the arrow points `registration → placement`).
- **Transform cache** — the four `{prefix}_{roi}_transformed.nii.gz` in `reg_dir`
  depend only on the immutable inverse warp, template, and FA grid, so they are reused
  across shapes, modes, and a later reanalysis of the same subject. Correct by
  construction, not merely an optimization.
- **Outer looping stays in the callers** — the pipeline's shapes × modes loop lives in
  `fsl.place_rois()`; reanalysis does one shape per invocation.

## Regression checks

How a change to the engine or a front end is shown not to have altered what a run
produces. Three kinds, cheapest first; each answers a different question.

- **Command snapshot** — the ordered list of tool commands a run's stages issue for one
  protocol, recorded and compared against a later recording of the same protocol. No
  tool executes, so it is gathered stage by stage rather than from one uninterrupted
  run. It answers "did what we ask the tools to do change?".
  _Avoid_: dry run (that is the CLI's preview of subjects and stages, not of commands).
- **Golden run** — an ROI-only run over the reference subject's fitted maps with the
  real tools, whose ROI positions and ALPS values are compared against recorded ones.
  It answers "did the placement or the numbers change?". The recorded values are the
  **golden**; a golden changes only deliberately, never as a side effect.
  _Avoid_: snapshot (that is the command snapshot); baseline.
- **Smoke run** — a full-pipeline run with the real tools on deliberately small data,
  checked for sane outputs rather than for particular values. It answers "do the
  stages still run end to end?". Its numbers carry no scientific meaning, and it may
  trade accuracy for speed in ways a real run never would.
  _Avoid_: end-to-end test (a full-size run on real data is also end to end).
- **Reference subject** — a subject from a public dataset whose derived data the
  golden run or the smoke run reads; each has its own. Fixed: replacing the golden
  run's means new goldens.
  _Avoid_: fixture (pytest's word for something else), test case, phantom.
