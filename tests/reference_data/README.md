# Reference data

The real-tool regression checks (PRD 0029) read derived volumes of a **reference
subject**. The volumes are not in the repository: they are assets on a dedicated
test-data release tag, downloaded into a local cache and verified against a SHA-256
committed in `__init__.py`. Changed data means a new tag and a new digest, never an
overwritten asset.

Real subject volumes are otherwise never published from this project. These are the
one exception: derivatives of public data released under CC0.

## Golden run: THP0001 (`thp0001-fitted-maps.tar.gz`, tag `test-data-v1`)

Subject `sub-THP0001`, session `THP0001CCF1`, acquisition `GD31`, run 01 of OpenNeuro
dataset [ds000206](https://openneuro.org/datasets/ds000206) ("Traveling Human Phantom"),
released under CC0. The dataset asks that this paper be cited:

> Magnotta VA, Matsui JT, Liu D, Johnson HJ, Long JD, Bolster BD Jr, Mueller BA, Lim K,
> Mori S, Helmer KG, Turner JA, Reading S, Lowe MJ, Aylward E, Flashman LA, Bonett G,
> Paulsen JS. Multicenter reliability of diffusion tensor imaging. *Brain Connectivity*.
> 2012;2(6):345-355. doi:10.1089/brain.2012.0112

The asset is a fitted-maps folder: the subject's FA, tensor, V1, V2, V3, L2 and L3 maps
and the inverse warp and brain mask of a full run, with the maps zeroed outside a slab
of slices around the ROIs. `derive_thp0001.py` makes it and refuses to unless the masked and the
full maps give identical ROI positions and ALPS values.

### Rebuilding it

With MRtrix3 and FSL installed, and the subject's DWI, bvec, bval and JSON sidecar
downloaded from ds000206 into a folder named `sub-THP0001`:

```sh
dti-alps run --subjects RAW/sub-THP0001 --output OUT --method Both
python -m tests.reference_data.derive_thp0001 OUT/sub-THP0001 ASSETS
```

`eddy` is not reproducible bit for bit, so a rebuild is new data: give it a new tag,
commit the SHA-256 the script prints, and regenerate the golden.

### Publishing it

The maintainer publishes the release by hand:

```sh
gh release create test-data-v1 ASSETS/thp0001-fitted-maps.tar.gz \
  --repo rmoskwa/Automated-ALPS-App \
  --title "Test data v1" \
  --notes "Reference data for the regression checks (PRD 0029). Derived from OpenNeuro ds000206 (CC0); see tests/reference_data/README.md. Not an application release." \
  --prerelease
```

`--prerelease` keeps it from becoming the repository's latest release.

## Smoke run: ds008695 sub-01 (`ds008695-smoke-subject.tar.gz`, tag `test-data-v1`)

Subject `sub-01`, session `ses-01` of OpenNeuro dataset
[ds008695](https://openneuro.org/datasets/ds008695) ("Multi-b-value longitudinal
test-retest diffusion MRI brain dataset", doi:10.18112/openneuro.ds008695.v1.0.1),
released under CC0. The dataset asks that this paper be cited:

> Pieciak T, Guadilla I, Ciupek D, Navarro-González R, Merino-Caviedes S,
> Villacorta-Aylagas P, Magdaleno Humayor L, Villa Aparicio M, Rueda-Ramos J,
> Santiesteban Mendo R, Moro Boyero R, Tristán Vega A. A multi-b-value test-retest
> diffusion MRI brain dataset for model validation and reproducibility assessment.
> 2026. doi:10.64898/2026.08.23.746449

The asset is a raw subject folder named `sub-01`: the session's AP series as the whole
brain resampled to 3 mm (80 × 80 × 46), keeping three b=0 volumes and sixteen directions
of the b=900 shell (the session has no b=1000), and its single reverse-PE b=0 volume on
the same grid, each with its gradient table and a sidecar cut down to the phase-encoding
direction and readout time. `derive_ds008695.py` makes it. It is small so that a run from
raw DWI takes minutes; the values such a run produces mean nothing.

The JHU FA template the smoke run registers to is not part of the asset or of the
repository. It comes from FSL's atlas package, installed with the tools from
`tests/tool-environment.yml`.

### Rebuilding it

With the session's `dwi` folder downloaded from ds008695 (no external tool is needed):

```sh
python -m tests.reference_data.derive_ds008695 DS008695/sub-01/ses-01/dwi ASSETS
```

The archive depends on the versions of numpy, scipy and nibabel that wrote it. If the
SHA-256 the script prints is not the committed one, the rebuild is new data: give it a
new tag and commit the digest.

### Publishing it

The maintainer adds it to the release by hand. Nothing already there is replaced:

```sh
gh release upload test-data-v1 ASSETS/ds008695-smoke-subject.tar.gz \
  --repo rmoskwa/Automated-ALPS-App
```
