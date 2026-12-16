# PRD 0029 — Regression checks: command snapshot, golden run, smoke run

Status: Accepted · Date: 2026-12-15 · Grilled: 2026-12-15 · Source: A request for a way to
know that changes to the GUI and to the engine's logistics do not alter what a run
produces, and that the preprocessing stages still work, without paying for a full run on
every change.

This PRD also serves as the ADR of record for the decisions below.

---

## Problem Statement

The GUI and the engine around the tools are changing quickly. Nothing in the test suite
shows that a run still produces the same ROIs and the same ALPS values afterwards, and
nothing runs the real tools at all in CI: the two real-binary test scripts read data that
exists on one machine only and are excluded from the CI run. A full run on real data
would answer both questions, but it takes many minutes even with a GPU for `eddy`, and
hosted runners have none.

## Solution

Three **regression checks**, cheapest first, each answering one question:

- A **command snapshot** records the tool commands a run's stages issue for a protocol
  and compares them with a committed recording. No tool executes. It answers "did what we
  ask the tools to do change?", on every push, in milliseconds.
- A **golden run** is an ROI-only run over a **reference subject**'s fitted maps with the
  real tools, compared against a committed **golden** of ROI positions and ALPS values.
  It answers "did the placement or the numbers change?", on every pull request, in
  seconds.
- A **smoke run** is a run from raw DWI with the real tools on a deliberately small
  reference subject, checked for sane outputs. It answers "do the stages still run end to
  end?", when the engine or the CLI changes, in minutes.

A full-size run on real data stays a local, pre-release activity and is not part of this
PRD.

The cost falls where the ROI-only run (PRD 0028) already cut the pipeline: everything
after DTI fitting is cheap and deterministic, so it gets exact comparison; everything
before it is expensive and not bit-reproducible, so it gets invariants on small data.

## User Stories

1. As a developer changing the GUI, I want a check that the commands a protocol issues are
   unchanged, so that a form or wiring change cannot silently alter a run.
2. As a developer refactoring the engine, I want every tool command of a run compared in
   order against a recording, so that a dropped or reordered flag is caught.
3. As a developer, I want the standard route without reverse PE, the standard route with
   a reverse-PE pair, the synB0 route and a registering ROI-only run each recorded, so
   that every tool the engine can issue is covered at least once.
4. As a developer, I want recorded commands free of machine-specific paths, so that a
   recording made on one machine compares equal on another.
5. As a developer who changed a command on purpose, I want one explicit flag that
   rewrites the recordings, so that an intended change is a reviewable diff.
6. As a reviewer, I want recordings and goldens stored as readable text, so that I can
   see exactly what changed in a pull request.
7. As a developer changing ROI placement, I want the placed ROIs of a real subject
   compared against recorded positions, so that an unintended shift is caught.
8. As a developer changing the ALPS calculation, I want ALPS-LAB and ALPS-PAS values of a
   real subject compared against recorded values, so that a numerical change is caught.
9. As a developer, I want both the Standard and the Adaptive ROI method and both a sphere
   and a square covered by the golden run, so that each placement path is checked.
10. As a developer, I want the golden run to finish in seconds, so that it can gate every
    pull request.
11. As a developer, I want a golden failure to mean the code changed, so that I never
    chase a difference caused by another machine's tool versions.
12. As a developer bumping a tool version, I want that to be one deliberate commit that
    regenerates the goldens, so that tool drift and code drift are never mixed.
13. As a developer changing preprocessing logistics, I want the real tools run from raw
    DWI through to an ALPS value, so that a broken hand-off between stages is caught.
14. As a developer, I want the smoke run to exercise reverse-PE correction, so that the
    route most cohorts take is the one that is proven to run.
15. As a developer, I want the smoke run to register against the real template, so that
    the stage whose quiet failure ruins ROI placement actually executes in CI.
16. As a developer, I want the smoke run to pass on a hosted runner without a GPU, so that
    it needs no special infrastructure.
17. As a developer, I want the smoke run to avoid flaky failures, so that a red result is
    worth reading.
18. As a developer, I want the smoke run triggered only when the engine or the CLI
    changes, or on demand, so that unrelated pull requests do not wait for it.
19. As a developer, I want the smoke run to inform and not block, so that a download
    hiccup cannot hold up a merge.
20. As a developer running the tests locally, I want plain `pytest` to stay offline and
    tool-free, so that the ordinary loop stays fast.
21. As a developer with the tools installed, I want one opt-in selection that runs the
    golden and smoke runs locally, so that I can reproduce a CI failure.
22. As a contributor without the reference data, I want it fetched and verified
    automatically when I opt in, so that I need no manual setup.
23. As a maintainer, I want the reference data pinned by checksum, so that the goldens
    are tied to exactly the bytes they were made from.
24. As a maintainer, I want the scripts that derive the reference data committed, so that
    the data can be rebuilt, audited and versioned.
25. As a maintainer, I want the datasets' authors credited beside the data, so that their
    acknowledgement requests are honoured.
26. As a maintainer, I want FSL installed at run time only and never bundled, so that the
    project stays within FSL's licence.
27. As a maintainer, I want the stale real-binary scripts removed, so that the suite holds
    no tests that can run on one machine only.
28. As a reader of the codebase, I want the three checks named in the glossary, so that
    "snapshot", "golden" and "smoke" each mean one thing.

## Implementation Decisions

### Command snapshot

1. **Recorded at the engine boundary.** The snapshot is the argv handed to the ToolRunner
   seam, captured with the existing recording fake. The CLI's dry-run output is not used:
   it presents subjects and stages, not commands.
2. **Gathered stage by stage.** The fake writes no files, by design, and the stages after
   DTI fitting read real images. So each tool-issuing stage is driven in run order
   (denoising, Gibbs ringing removal, preprocessing, DTI fitting, registration, the warp
   step of ROI placement) with small synthetic inputs seeded where a stage needs them, and
   the recorded commands are joined into one ordered list per protocol. The fake is not
   taught to fabricate images.
3. **Four protocols.** Standard route with no reverse PE; standard route with a
   reverse-PE pair; synB0 route; an ROI-only run with no warp in the folder. Each uses ROI
   method Both and ALPS method Both.
4. **Normalised paths.** Temporary and install-specific path prefixes are replaced with
   placeholders before comparison.
5. **Plain committed text, explicit rewrite.** Recordings are JSON files beside the tests.
   A single pytest option rewrites them; nothing else does. No snapshot library is added.

### Golden run

6. **Reference subject.** Subject THP0001 of OpenNeuro ds000206 (CC0): its fitted maps
   and the inverse warp of an earlier full run, forming a fitted-maps folder that reuses
   the warp. Only the warp-application tool executes.
7. **Masked, not cropped.** The maps are zeroed outside a slab around the ROIs. The grid
   is unchanged, so the warp stays valid, and the files compress to a few megabytes. Made
   once with a check that the masked and the full inputs produce identical results; the
   slab is widened until they do.
8. **One protocol.** ROI method Both, the default sphere plus one square, ALPS method
   Both.
9. **What the golden holds.** Per ROI: centroid and voxel count, compared exactly. Per
   results row: the ALPS values, compared to a relative tolerance of 1e-6. Values are
   parsed from the results on disk; no file is compared byte for byte.
10. **Made in the pinned environment only.** A golden is generated only inside an
    environment built from the committed tool environment file. A tool-version bump is its
    own commit and regenerates the goldens.

### Smoke run

11. **Reference subject.** Subject 01, session 01 of OpenNeuro ds008695 (CC0), whole
    brain, resampled to about 3 mm, keeping a few b=0 volumes and a subset of the b=900
    shell (the dataset has no b=1000), with its single reverse-PE b=0. About 7 MB.
12. **A full run from raw DWI**, reverse-PE pair scheme, ROI method Both, ALPS method
    Both, with real registration against the JHU FA template.
13. **Speed over accuracy.** Through the existing per-stage option mechanism the smoke run
    seeds `eddy`, tells it to treat the data as shelled, fixes its thread count, and gives
    `fnirt` coarser settings than a real run. The application's defaults do not change.
    The ceiling is fifteen minutes on a hosted runner including tool install; if exceeded,
    the data is made coarser before anything else.
14. **Invariants, not values.** The expected outputs exist with consistent shapes; the
    rotated gradient directions are unit length; FA lies in [0, 1]; every ROI lies inside
    the brain mask; the ALPS values are finite and positive.
15. **Template installed, never committed.** The JHU FA template comes from FSL's atlas
    package, installed into the runner. Neither the repository nor the test-data release
    gains an FSL-licensed file.

### Shared plumbing

16. **One entry point for real-tool checks.** The golden run and the smoke run call the
    CLI's `run` verb in-process. Neither goes through a subprocess or the GUI.
17. **Tools from one pinned environment file.** MRtrix3 and per-tool FSL packages are
    installed with micromamba from a committed, version-pinned file and cached. The golden
    job installs the subset it needs. The MRtrix3 container image was rejected (decision
    R3). FSL is installed at run time and is never baked into an artifact.
18. **Reference data as release assets.** The derived volumes are assets on a dedicated
    test-data tag. A small standard-library helper downloads them into a local cache and
    verifies a committed SHA-256. Changed data means a new tag, never an overwrite. The
    maintainer publishes the release.
19. **Derivation scripts committed.** The scripts that turn the OpenNeuro originals into
    the masked fitted maps and the small raw subject live in the repository, with the
    citations both datasets ask for.
20. **Publishing rule narrowed.** The rule that real subject volumes are never published
    stays, with an exception for these derivatives of public CC0 data.
21. **Opt-in marker.** The golden and smoke tests carry an `integration` marker that the
    default pytest configuration deselects. Selecting the marker runs them and fetches the
    data if it is missing.
22. **CI layout.** Command snapshots run in the existing test matrix. The golden run is a
    new job on every pull request, on one Python version, and blocks merge. The smoke run
    is a separate workflow, triggered by pull requests that touch the engine or the CLI
    and by manual dispatch, and does not block. No scheduled run.
23. **Old scripts removed.** The two real-binary test scripts, their exclusion from the CI
    run and their lint exemptions are deleted when the smoke run lands.

### Order of delivery

Three deliveries: command snapshot; golden run (which brings the environment file, the
data helper and the marker); smoke run (which reuses them and removes the old scripts).

## Testing Decisions

- A good check here asserts what a run asks of the tools or what it leaves on disk, never
  how the engine is arranged inside. A refactor that preserves behaviour must leave all
  three green without edits.
- The command snapshot's seam is the ToolRunner seam (PRD 0001), the highest point at
  which commands are visible. Prior art: the per-stage argv tests over the recording fake.
- The golden run's and the smoke run's seam is the CLI's `run` verb called in-process.
  Prior art: the ROI-only CLI tests.
- GUI changes are covered indirectly: the form model must produce the same batch
  configuration as the equivalent CLI flags, and the checks above cover what that
  configuration does.
- The helper that fetches reference data is tested for a checksum mismatch being an
  error, without touching the network.

## Out of Scope

- A full-size run on real data in CI.
- Golden comparison of anything before DTI fitting.
- Real-tool coverage of the synB0 route and of the no-reverse-PE route; both are covered
  by command snapshots only.
- Driving the GUI in tests.
- A scheduled (nightly) run.
- Publishing the test-data release, which the maintainer does by hand.

## Rejected Alternatives

- **R1. Snapshot the dry-run output.** It prints subjects and stages, not commands, so a
  changed flag would pass.
- **R2. A fake that fabricates output files,** so one uninterrupted faked run reaches the
  end. It would have to invent images good enough for registration and placement, which
  is a second pipeline to maintain.
- **R3. The MRtrix3 container image.** About 1 GB, an older FSL, the registration tools
  off the path and unverified in its minified FSL.
- **R4. Git LFS for the reference data.** Workable, but every clone then needs LFS and
  carries pointers; a checksummed release asset keeps clones plain.
- **R5. Reusing the existing warp in the smoke run** to avoid installing the template. A
  run from raw DWI always registers, and the existing warp belongs to another subject's
  full-resolution grid, so registration would never execute in CI.
- **R6. A thin slab for the smoke subject.** It would not register to the template, so the
  smoke run could never reach its last three stages.
- **R7. Golden values for the smoke run.** `eddy` is not reproducible across CPU and GPU,
  thread counts and versions.
- **R8. Production `fnirt` settings in the smoke run.** `fnirt` alone took over five
  minutes on the candidate subject; the smoke run proves that stages run, not that they
  are accurate.
- **R9. A nightly smoke run.** With pinned tools, a run on unchanged code re-proves
  yesterday's result.

## Further Notes

- Measured on the candidate smoke subject (80×80×46, 19 volumes, four threads, one
  workstation): whole run 8 min 9 s, of which `topup` 57 s, `eddy` on a GPU 76 s and
  `fnirt` 5 min 37 s. `eddy` on a CPU is untimed.
- At 3 mm the default 2.5 mm sphere is a single voxel. Placement succeeds; the values
  mean nothing, as the definition of a smoke run says.
- FSL's licence permits non-commercial use. This PRD assumes no financial return is tied
  to the project.
- Acknowledgements requested by the datasets: Magnotta et al. 2012 (ds000206); Pieciak et
  al. 2026 (ds008695).
