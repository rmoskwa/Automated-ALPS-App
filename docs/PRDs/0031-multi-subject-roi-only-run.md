# PRD 0031 — Multi-subject ROI-only runs

Status: Accepted · Date: 2026-12-16 · Grilled: 2026-12-16 · Source: A request to run the
"Fitted maps (ROI-only)" start point over many already-fitted subjects (50–100) whose folders
share one layout, instead of one subject per run. Spec: issue #76.

This PRD also serves as the ADR of record for the decisions below. It amends PRDs 0028 and
0030.

---

## Problem Statement

PRDs 0028 and 0030 restrict an ROI-only run to one subject. A researcher with a study's worth
of fitted subjects must set up and launch the start point once per subject, retyping the same
name patterns, and a subject with a missing or misnamed file is found only when its turn
comes.

## Solution

The fitted-inputs panel holds a **list of fitted-maps folders**, one subject each; a single
subject is a list of one. The **name patterns are the folder layout**: tuned once, applied to
every folder. Folders are added in bulk like raw-DWI subjects. It is all or nothing: a folder
fits the layout or has a **folder issue** (amber in the list; selecting it shows its role
table), and no folder is adjusted on its own. The run is blocked until every folder is OK. An
N/M counter beside each name pattern shows how many folders it matches.

## Amendments

| Earlier decision | Becomes |
| --- | --- |
| PRD 0028, out of scope: more than one subject per ROI-only run | In scope: one subject per fitted-maps folder. |
| PRD 0030, out of scope: more than one subject per run | Same. |
| PRD 0030, 4 — one role → path mapping in the batch config | One role → path mapping **per subject**; still resolved paths, never folders plus patterns, and the engine still never globs during a run. |
| PRD 0030, 8 — subject id from the FA file's directory | Unchanged for one subject picked by hand; with folders, the folder's path under the ID-depth rule (the same directory when FA sits at the folder's top). |
| PRD 0030, 9 — hand-picked rows win | Still true, but hand-picking exists only while the list holds at most one folder. |
| Warp reused when the warp row holds a path; clearing the row forces registration | One **warp reuse** checkbox for the whole run. |

All other decisions of PRDs 0028 and 0030 stand.

## Implementation Decisions

### Model

1. **One list, not two modes.** A single subject is a list of one folder (or none, with rows
   picked by hand). There is no separate single-subject panel.
2. **The name patterns are the folder layout.** No folder is a template; the first one is
   only where the patterns happen to be tuned. Patterns stay a remembered preference
   (PRD 0030 decision 10).
3. **All or nothing.** No per-folder patterns, hand-picks or warp choice. A folder is fixed on
   disk, by the shared patterns, or removed from the run.

### Engine

4. **Fitted inputs move onto each subject.** Each subject carries its own role → path mapping;
   the batch-wide mapping goes away (pre-release, no shim).
5. **Refusals apply to every subject**: the pre-write refusal (output-directory containment,
   header checks) over each subject's inputs, and the existing Subject ID collision refusal.
6. **Folder expansion is an engine function** beside discovery, so the fitted-maps module
   stays the only code that globs. A picked folder in which the FA pattern matches is one
   subject; otherwise every folder directly inside it is one, **whether or not anything
   matches in it**, so a subject named entirely another way is never silently dropped.
7. **Warp reuse is uniform.** `run_roles` and preflight take it from the checkbox. On: every
   subject's warp (and optional brain mask) is read, and a missing warp is a folder issue.
   Off: registration runs for every subject.

### GUI

8. **A folder issue** is a role the run reads that is missing, ambiguous or fails the header
   check. Status is binary per folder, with a short summary ("2 missing", "1 ambiguous",
   "header mismatch").
9. **Layout.** The folder list (Subject ID | Folder | Status; affected rows amber, not red,
   matching the readiness strip) sits above the existing role table, which shows the selected
   folder. After an Add, the first affected folder is selected, else the first. Patterns stay
   editable whichever folder is selected; an edit re-checks every folder.
10. **Hand-picking only for one folder.** Adding a second folder is refused while any row is
    picked by hand. With two or more folders, each row's Browse and Clear are disabled; they
    return when the list is back to one.
11. **Removal, not repair.** One or several folders can be removed. Adding the same folder
    twice is ignored.
12. **Blocked until clean.** With two or more folders, every folder issue collapses into one
    Blocker, "N folders have issues", targeting Data Input. Nothing is skipped. Ready text:
    "✓ Ready to run N subjects (ROI-only)".
13. **Match counter per pattern.** N/M, where N counts folders in which the pattern matches
    exactly one file. Shown only with two or more folders, hidden on rows the run does not
    read, amber when N < M, display only. Header problems are not counted: they belong to
    the folder, so every counter can read M/M while a folder is still amber.
14. **Checking is synchronous** after an Add, a pattern edit, an ALPS-method change, a
    warp-reuse toggle or Re-check (about 700 header reads for 100 subjects).
15. **Nothing new is remembered.** The warp-reuse checkbox starts off every launch, is not
    saved, and is not in a protocol file (it describes the subjects' data, so it is run
    placement). The raw-DWI and fitted lists are separate, kept for the session, and never
    saved (PRD 0028 decision 22 stands).
16. **Decisions live in the form model**; the Qt adapter only renders them.

### CLI

17. **No CLI change here.** A repeatable `--fitted` or a parent-folder flag, plus pattern
    flags, are a follow-up built on decisions 4–7.

## Testing Decisions

Three existing seams, no new one:

- **ROI-only run through the batch route** with `FakeToolRunner`: several subjects, each with
  its own inputs, give one output folder, completion marker and CSV row each; warp reuse on
  and off; output inside any subject's folder and Subject ID collisions refused before
  anything is written; resume skips completed subjects.
- **The engine's fitted-maps API**: folder expansion (the folder itself, folders directly
  inside, ones with no matches, `registration/` patterns resolved per folder).
- **The pure form model**: folder views and summaries, counters, the single blocker and ready
  text, the hand-pick refusal, Browse/Clear enablement, selection after an Add, removal and
  duplicates, one subject per folder in the built batch state, warp reuse driving read roles
  and preflight.

## Out of Scope

- CLI parity (follow-up).
- Background checking; revisit only if real data feels slow.
- A clickable counter.
- Any per-folder adjustment; running the good folders and skipping the rest.
- Remembering either list, the start-point selector or the warp-reuse checkbox.
- FSL-order tensors and a brain mask without a warp (PRD 0030 stands).

## Rejected Alternatives

- **Two modes, a single-subject panel and a multi-subject panel.** Two sets of widgets and
  rules for one concept; a single subject is just a list of one.
- **A template subject whose files define the layout.** Privileges one folder and invites
  "copy what this folder has", which hand-picked paths cannot be. The patterns already are
  the layout.
- **Translating a hand-picked file into a pattern.** File names usually carry the subject id,
  so the literal name does not generalise.
- **Dropping hand-picking entirely.** Loses PRD 0030's scattered-inputs case for one subject.
- **Adding only folders directly inside that match at least one pattern.** A subject named
  entirely another way would vanish silently.
- **Running the good folders and skipping the affected ones.** A silent partial batch; the
  user removes a folder deliberately instead.
- **Sending folders plus patterns to the engine.** Reverses PRD 0030 decision 4 and ties a
  run to a discovery made at another moment.
- **Inferring warp reuse from the folders.** Ambiguous when some folders have a warp and
  others do not; one explicit choice keeps a run uniform.
- **Warp reuse on by default.** A set of folders without warps would open all amber.
