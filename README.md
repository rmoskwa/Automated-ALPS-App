# Automated ALPS App

Automated DTI-ALPS (Diffusion Tensor Imaging Along the Perivascular Space) analysis tool. Uses template-based registration to place ROIs in projection and association fiber regions, then calculates the DTI-ALPS index from diffusion tensor imaging data.

**In:** a folder of DWI subjects: single-shell NIfTI + `.bvec` / `.bval`, optionally a reverse phase-encode image for distortion correction. See [Input data](#input-data).

**Out:** an `alps_results.csv` with one row per subject (left, right, and combined ALPS index), the ROI masks each number came from, and a timestamped run log.

The app can run in two ways:
1. **GUI** for setting up and inspecting a study,
2. **CLI** for headless batch processing on a cluster.

## Quick start

```bash
pipx install dti-alps                                      # or grab the AppImage
dti-alps                                                   # launch the GUI
dti-alps run --subjects /data/cohort --output /data/out     # or process a cohort headless
```

MRtrix3 and FSL are **not** bundled — see [Requirements](#requirements).

## Installation

Four routes. Pick by what you already have:

- **pipx** — you have Python 3.10+ and want `dti-alps` on your `PATH`
- **AppImage** — you want a double-click file and no Python setup
- **conda** — you already manage environments with conda
- **From source**

Whichever you choose, MRtrix3 and FSL must be installed separately and on your
`PATH` (see [External neuroimaging software](#external-neuroimaging-software)).

<details>
<summary><b>Install with pipx</b> — isolated environment, <code>dti-alps</code> on your PATH</summary>

If you have Python 3.10+, [`pipx`](https://pipx.pypa.io/) installs the app into
an isolated environment and puts the `dti-alps` command on your `PATH`:

```bash
pipx install dti-alps
dti-alps            # launch the GUI
```

Update with `pipx upgrade dti-alps`.

Plain `pip install dti-alps` inside a **virtualenv** works too and provides the
same `dti-alps` command.

</details>

<details>
<summary><b>Download the AppImage</b> — no Python needed</summary>

For a double-click file with no Python setup, grab the latest Linux **AppImage**
from the [Releases page](https://github.com/rmoskwa/auto-DTI-ALPS/releases):

```bash
chmod +x dti-alps-*-x86_64.AppImage
./dti-alps-*-x86_64.AppImage
```

The AppImage bundles the app and its Python dependencies. To update, download
the newer AppImage and replace the old file.

All CLI arguments are forwarded, so substitute `./dti-alps-*.AppImage` anywhere
this README says `dti-alps` (e.g. `./dti-alps-*.AppImage view /path`).

> **Qt runtime note:** the GUI uses Qt 6, which needs `libxcb-cursor0` on the
> host. See [Troubleshooting](#troubleshooting) if it fails to start.

</details>

<details>
<summary><b>Install into a conda environment</b></summary>

Take Qt (and the other compiled dependencies) from conda-forge, then let pip add
the app itself:

```bash
conda install -c conda-forge pyside6 numpy scipy nibabel
pip install dti-alps
```

pip recognises the conda-provided packages as satisfying its requirements and
installs only `dti-alps` on top, so Qt and its C libraries stay under conda's
control as one consistent set. Keeping the environment on a single channel
avoids mismatches between those libraries:

```bash
conda config --add channels conda-forge
conda config --set channel_priority strict
```

If the GUI fails to start with an `undefined symbol` error, see
[Troubleshooting](#troubleshooting).

</details>

<details>
<summary><b>From source</b> — development</summary>

```bash
pip install -e ".[gui]"
```

</details>

## Requirements

Python 3.10+, plus MRtrix3 and FSL on your `PATH`.

<details>
<summary><b>Python dependencies</b> — installed automatically</summary>

- [NumPy](https://numpy.org/)
- [NiBabel](https://nipy.org/nibabel/)
- [SciPy](https://scipy.org/)
- [PySide6](https://doc.qt.io/qtforpython/) — the Qt toolkit for the GUI and results viewer

The engine (`dti_alps.processing.*`) is Qt-free and imports PySide6 lazily, so
headless CLI use (`run`, `reanalyze`, `report`) and library use never load Qt.

</details>

### External neuroimaging software

These third-party programs must be installed and available on your system PATH.
`dti-alps run` checks for them before starting and exits with code `3` if any
are missing.

| Package | Install | Provides |
|---------|---------|----------|
| [MRtrix3](https://www.mrtrix.org/) (required) | https://www.mrtrix.org/download/ | Preprocessing, tensor fitting, brain masking |
| [FSL](https://fsl.fmrib.ox.ac.uk/fsl/) (required) | https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation | Registration, warping, eddy/topup |

**Versions.** Developed and tested with **MRtrix3 3.0.7** and **FSL 6.0.7**.
MRtrix3 3.0.0 or newer is required, since `dwifslpreproc` does not exist under
that name in earlier releases. Other FSL 6.0 releases are expected to work but
are not routinely tested. A CUDA build of `eddy` is used when one is on your
`PATH`, with the CPU build as the fallback.

<details>
<summary><b>MRtrix3 commands used, by pipeline stage</b></summary>

| Command | Pipeline Stage | Purpose |
|---------|---------------|---------|
| `dwidenoise` | Denoising | Marchenko-Pastur PCA thermal noise removal |
| `mrdegibbs` | Gibbs Removal | Gibbs ringing artifact correction |
| `dwifslpreproc` | Preprocessing | Eddy current, motion, and distortion correction |
| `dwi2tensor` | Tensor Fitting | Fit diffusion tensor model to DWI data |
| `tensor2metric` | Metric Extraction | Extract FA, eigenvectors (V1-V3), and eigenvalues (L1-L3) |
| `dwi2mask` | Preprocessing | Brain mask generation from DWI |
| `dwiextract` | B0 Extraction | Extract b=0 volumes from DWI |
| `mrmath` | B0 Extraction | Average multiple b=0 volumes |
| `mrconvert` | Format Conversion | Image format conversion and header manipulation |

</details>

<details>
<summary><b>FSL commands used, by pipeline stage</b></summary>

| Command | Pipeline Stage | Purpose |
|---------|---------------|---------|
| `flirt` | Registration | Linear (affine) FA-to-template registration |
| `fnirt` | Registration | Non-linear FA-to-template registration |
| `invwarp` | Registration | Generate inverse warp field for ROI transformation |
| `applywarp` | ROI Placement | Transform ROI templates from standard to native space |
| `fslmaths` | Masking | Apply brain mask to FA image |
| `eddy` | Preprocessing | Eddy current and motion correction |
| `topup` | Preprocessing | Susceptibility-induced distortion field estimation |
| `applytopup` | Preprocessing | Apply topup distortion correction |

</details>

## Input data

Each subject is a folder holding:

| File | Required | Notes |
|------|----------|-------|
| DWI image, `.nii` or `.nii.gz` | yes | 4D, with at least one b=0 volume |
| `.bvec` and `.bval` | yes | FSL format, same filename stem as the DWI image |
| `.json` sidecar | no | BIDS fields; supplies the phase-encoding direction and readout time |
| Reverse phase-encode b=0 image | no | Enables susceptibility distortion correction (see below) |

**Single-shell data only.** The pipeline fits one diffusion tensor and expects
b=0 volumes plus a single diffusion-weighted shell, typically around
b=1000 s/mm². Multi-shell acquisitions are not supported yet: extract one shell
first, for example with MRtrix3's `dwiextract -shells 0,1000`.

**Phase encoding.** The phase-encoding direction and total readout time are read
from the JSON sidecar (`PhaseEncodingDirection`, `TotalReadoutTime`). Without a
sidecar, set them yourself: `--pe-dir` and `--readout` on the command line, or
the matching fields on the GUI's Data Input page.

**Reverse phase-encode image.** The RPE scheme says what you acquired:

| RPE scheme | Use when |
|------------|----------|
| `none` (default) | There is no reverse phase-encode data. Eddy-current and motion correction only. |
| `pair` | A b=0 image was acquired with the opposite phase encoding. |
| `all` | The whole DWI series was acquired in both directions. |
| `header` | The phase-encoding information should be taken from the image headers. |

For `pair`, the reverse phase-encode image is found in the subject's folder by
name. Either of these layouts works:

```
sub-01/ses-01/dwi/                      # BIDS: the dir- entity is reversed
├── sub-01_ses-01_dir-AP_dwi.nii.gz     # the DWI series (+ .bvec .bval .json)
└── sub-01_ses-01_dir-PA_dwi.nii.gz     # one reversed b=0 volume

subject_01/                             # non-BIDS: a recognised name
├── dwi.nii.gz                          # the DWI series (+ .bvec .bval)
└── b0_PA.nii.gz                        # also *_AP, *b0_pair*, *RPE*, *reverse*
```

The image can be a single reversed b=0 volume, which is paired with the first
b=0 volume of the DWI series automatically, or a ready-made pair with the DWI's
own direction first. To choose the file yourself, use **Set Reverse PE Image...**
in the GUI's subject list, or `--rpe` with `--dwi` on the command line.
`dti-alps run ... --dry-run` prints the image each subject resolved to.

## Example dataset

A worked example on public data: one session of OpenNeuro
[ds008695](https://openneuro.org/datasets/ds008695) (CC0), which has an AP DWI
series and a single reversed (PA) b=0 volume. The series is multi-shell, so the
example extracts the b=800 shell first.

```bash
# 1. Download one session (about 215 MB). Needs the AWS CLI; no account required.
aws s3 sync --no-sign-request \
    s3://openneuro.org/ds008695/sub-01/ses-01/dwi raw

# 2. Keep the b=0 volumes and the b=800 shell, alongside the PA image
mkdir example
dwiextract raw/sub-01_ses-01_dir-AP_dwi.nii.gz example/sub-01_ses-01_dir-AP_dwi.nii.gz \
    -fslgrad raw/sub-01_ses-01_dir-AP_dwi.bvec raw/sub-01_ses-01_dir-AP_dwi.bval \
    -shells 0,800 \
    -export_grad_fsl example/sub-01_ses-01_dir-AP_dwi.bvec example/sub-01_ses-01_dir-AP_dwi.bval
cp raw/sub-01_ses-01_dir-AP_dwi.json raw/sub-01_ses-01_dir-PA_dwi.* example/

# 3. Run the pipeline with distortion correction from the AP/PA pair
dti-alps run --subjects example --rpe-scheme pair --output example_out
```

In the GUI, the equivalent of step 3 is: **Add Folder...** → `example`, set
**RPE Scheme** to `pair`, choose an output directory, and press **Run Pipeline**.

**What to expect.** One subject, named `example` after its folder, completing
all nine stages. On a workstation with a CUDA build of `eddy` this takes about
8 minutes; CPU-only `eddy` takes considerably longer.

```
example_out/
├── alps_results.csv                # Standard ROI placement
├── alps_results_rois_adaptive.csv  # Adaptive ROI placement
├── dti_alps_<timestamp>.log
└── example/
    ├── example_b0_pair.nii.gz      # the AP+PA pair built for distortion correction
    ├── example_dwi_preproc.nii.gz  # corrected DWI series
    ├── example_FA.nii.gz           # FA, eigenvalue and eigenvector maps
    ├── registration/
    ├── rois/
    └── rois_adaptive/
```

Reference values from our run (MRtrix3 3.0.7, FSL 6.0.7, `eddy_cuda10.2`):

| ROI placement | ALPS-LAB left / right / combined | ALPS-PAS left / right / combined |
|---------------|----------------------------------|----------------------------------|
| Standard (`alps_results.csv`) | 1.91 / 1.67 / 1.79 | 2.19 / 1.94 / 2.06 |
| Adaptive (`alps_results_rois_adaptive.csv`) | 1.65 / 1.48 / 1.57 | 1.90 / 1.82 / 1.86 |

Your numbers will not match to every decimal: GPU `eddy` is not bit-reproducible
and tool versions differ. Across our own test runs of this session the Adaptive
values moved by about 0.01 and the Standard values by up to about 0.1. `dti-alps view example_out`
opens the result so you can check the ROI placement.

## Usage

```bash
dti-alps                    # Launch GUI (default)
dti-alps run --subjects /data/cohort --output /data/out   # Process a cohort
dti-alps view               # Launch Results Viewer
dti-alps view /path         # Launch viewer with specific output folder
dti-alps report /path       # Generate quality reports
dti-alps reanalyze /path --sphere 3  # Reanalyze with different ROI shapes
```

`dti-alps VERB --help` lists the flags for any one verb.

### Headless processing

`dti-alps run` executes the whole pipeline with no display attached.

```bash
# The simplest complete run: discovery, defaults, one command
dti-alps run --subjects /data/cohort --output /data/out

# A BIDS cohort, a protocol exported from the GUI, tuned ROIs
dti-alps run --subjects /bids/sub-*/ses-1/dwi --output /data/out \
    --config study-protocol.json --id-depth 3 --sphere 2,3 --nthreads 8

# Check what would happen before committing to a long run
dti-alps run --subjects /bids/sub-*/ses-1/dwi --output /data/out --dry-run

# Pick up where a preempted node left off
dti-alps run --subjects /data/cohort --output /data/out --resume
```

### Protocol files

Rather than retyping long argument lists, save the analysis settings once and pass the file. Export a **config file** from the GUI's **Output Setup** page, then hand it to any run:

```bash
dti-alps run --subjects /data/cohort --output /data/out --config study-protocol.json
```

A protocol file holds *what the analysis is*; it is portable and shareable across machines. Where the results land is never part of it, which is why `--output` is always required.

`--opt STAGE:NAME=VALUE` sets any tool option inline, so you are never blocked on authoring a file:

```bash
dti-alps run --subjects /data/cohort --output /data/out \
    --opt dwifslpreproc:-eddy_options='--repol --slm=linear'
```

<details>
<summary><b>Subject discovery and IDs</b> — <code>--subjects</code>, <code>--id-depth</code></summary>

Discovery scans a folder and, failing that, its immediate
subdirectories. Deeper trees are reached with a shell glob. If filenames
are similar (e.g. a scan protocol named all subfolders + subfiles for each
subject identically), use `--id-depth` or the "ID Depth" spinner in the GUI
to disambiguate. For example: `--id-depth 3` files `sub-01/ses-1/dwi` as `sub-01_ses-1_dwi`.
A run refuses to start if two subjects would resolve to the same identifier.

</details>

<details>
<summary><b>Exit codes</b> — 0 success, 1 partial failure, 2 usage, 3 preflight, 130 interrupted</summary>

For branching in a job script:

| Code | Meaning |
|------|---------|
| `0`  | Every subject completed |
| `1`  | Finished with at least one failure |
| `2`  | Usage or configuration error |
| `3`  | Preflight failure — a required MRtrix3/FSL command is missing |
| `130`| Interrupted with Ctrl-C (the results CSV is still written) |

</details>

<details>
<summary><b>Console output and logging</b> — <code>--quiet</code></summary>

Raw MRtrix3 and FSL output is shown by default, so an eddy failure can be
diagnosed without re-running; `--quiet` reduces it to stage- and subject-level
lines. Either way the run leaves a timestamped `dti_alps_*.log` in the output
directory, the same record the GUI console produces.

</details>

## Output

A run fills `--output` with one directory per subject plus the cohort-level results:

```
/data/out/
├── alps_results.csv              # one row per subject: left, right, combined ALPS
├── alps_results_sphere2.csv      # one more CSV per extra ROI shape
├── dti_alps_20260803_141200.log  # the full run log
└── sub-01/
    ├── alps_result.json          # per-subject completion marker; --resume reads this
    ├── registration/             # brain mask, skull-stripped FA, transforms
    ├── rois/                     # the four masks: sub-01_left_proj.nii.gz, ...
    └── ...                       # intermediate NIfTIs (denoised, tensor, FA)
```

- `dti-alps view /data/out` opens this folder in the results viewer
- `dti-alps report /data/out` adds a `quality_report_{shape}.csv` alongside the results.

## Troubleshooting

<details>
<summary><b>GUI fails to start with an <code>xcb</code> platform-plugin error</b></summary>

The GUI uses Qt 6, which needs `libxcb-cursor0` on the host:

```bash
sudo apt install libxcb-cursor0     # Debian/Ubuntu
```

</details>

<details>
<summary><b>GUI fails to start with an <code>undefined symbol</code> error naming <code>libharfbuzz</code> or <code>libfreetype</code></b></summary>

In a conda environment, this means the environment's font libraries disagree with each other:

```bash
conda install -c conda-forge freetype harfbuzz --update-deps
```

The headless verbs (`run`, `reanalyze`, `report`) never load Qt, so they keep working regardless.

</details>

<details>
<summary><b>A run exits immediately with code 3</b></summary>

Preflight found a required MRtrix3 or FSL command missing from your `PATH`. The message names the command; see
[External neuroimaging software](#external-neuroimaging-software) for which package provides it.

</details>
